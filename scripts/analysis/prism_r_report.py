"""Stage B1 / B1b report (CP-10d 0028), exactly as pre-registered in docs/PRISM_R.md. Development runs only (CIFAR-100,
main and budget_3_6_12, dev seeds 0-2, validation hold-out). Uses ONLY validation accuracy for the verdicts; test
accuracy is not read.

Usage:
  python scripts/analysis/prism_r_report.py log/ [--seeds 0 1 2] [--rounds 100]

Prints
  1. pooled validation table: per arm, the mean val accuracy of the last 10 rounds of each (setting, seed) run, the
     pooled mean over the 6 runs, and collapse rounds (val_stats.n_classes_pred == 1 at a round > 2);
  2. the pre-registered verdicts:
       B1   fedhera_prismagg_m2 vs fedhera_m2: SUCCESS iff pooled gain > 0 and no collapse of fedhera_prismagg_m2;
       B1b  fedprism_r32 and fedprism_r64 vs fedhera_m2: SUCCESS iff pooled val > fedhera_m2's and no collapse;
     plus the B4 communication rule for every candidate, in each setting (recorded 2026-12-19, docs/PRISM_R.md):
     bytes UP per round <= FedHera M2's (sum over the selected clients, mean over rounds and seeds); download and
     total are reported, not part of the rule;
  3. accuracy vs bytes: per arm and setting, pooled val, MB up / round and MB down / round (logged bytes_up; downloads:
     FedHera logged bytes_down, FedPRISM analytic = selected clients x global LoRA of 12 layers at the run's rank) and
     the per-tier upload / download of FedPRISM r vs FedHera M2's logged per-tier r_tot.
Refusal: a missing or incomplete run, a run without val accuracy or val_stats, or a (setting, seed) group whose arms ran
on different device models -> the verdicts are WITHHELD (exit code 2); the tables still print what exists.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cp10_runs import FEDPRISM, load_runs  # noqa: E402
from select_cp10 import collapsed_rounds, last10  # noqa: E402
from utils.lora_rank import lora_bytes_per_layer  # noqa: E402

SETTINGS = ['main', 'budget_3_6_12']
SEEDS = [0, 1, 2]
ARMS = [('fedprism_r16', FEDPRISM), ('fedprism_r32', 'fedprism_r32'), ('fedprism_r64', 'fedprism_r64'),
        ('fedhera_m1', 'fedhera_m1'), ('fedhera_m2', 'fedhera_m2'), ('fedhera_prismagg_m2', 'fedhera_prismagg_m2')]
REF = 'fedhera_m2'
TIER_NAMES = ['low', 'mid', 'high']


def rank_of(run):
    return int(((run.get('man') or {}).get('prism') or {}).get('prism_lora_r') or 16)


def layers_of(run):
    c = (run.get('man') or {}).get('config', {}) or {}
    return [int(c.get(f'heterogeneous_group{g}_lora', d)) for g, d in enumerate((6, 9, 12))]


def bytes_per_round(arm, run):
    """(mean bytes up, mean bytes down) per round, and {tier: (mean up, mean down) per client}."""
    ups, downs, tier = [], [], {}
    man = run.get('man') or {}
    tiers = man.get('tier') or []
    if arm.startswith('fedhera'):
        for row in run['rounds']:
            ups.append(float(row.get('bytes_up', 0)))
            downs.append(float(row.get('bytes_down', 0)))
            if int(row.get('round', 0)) >= 1:
                for c in row.get('clients') or []:
                    b = 1536 * 4 * c['r_tot']
                    tier.setdefault(int(c['tier']), []).append(b)
        return float(np.mean(ups)), float(np.mean(downs)), {g: (float(np.mean(v)), float(np.mean(v)))
                                                            for g, v in tier.items()}
    per = lora_bytes_per_layer(rank_of(run))
    layers = layers_of(run)
    for row in run['rounds']:
        sel = row.get('selected') or []
        ups.append(float(row['bytes_up']) if row.get('bytes_up') is not None
                   else float(sum(layers[tiers[i]] * per for i in sel)))
        downs.append(float(len(sel) * 12 * per))
    return float(np.mean(ups)), float(np.mean(downs)), {g: (k * per, 12 * per) for g, k in enumerate(layers)}


def report(runs, seeds=SEEDS, n_rounds=100, out=print):
    problems, rows, pooled, coll, models = [], {}, {}, {}, {}
    for name, ra in ARMS:
        for s in SETTINGS:
            for k in seeds:
                r = runs.get((s, ra, k))
                if r is None:
                    problems.append(f'MISSING {s}/{name}/seed {k}')
                    continue
                if r['n_rounds'] < n_rounds:
                    problems.append(f'INCOMPLETE {s}/{name}/seed {k}: {r["n_rounds"]}/{n_rounds}')
                v = last10(r['ev'], 'val_acc')
                if v is None:
                    problems.append(f'NO val accuracy {s}/{name}/seed {k}')
                if not any('val_stats' in e for e in r['ev']):
                    problems.append(f'NO val_stats {s}/{name}/seed {k} (collapse cannot be checked)')
                rows[(name, s, k)] = v
                coll.setdefault(name, []).extend(f'{s}/seed {k}/round {t}' for t in collapsed_rounds(r['ev']))
                models.setdefault((s, k), set()).add(r['model'])
    for (s, k), m in sorted(models.items()):
        if len(m) > 1:
            problems.append(f'GPU MIX ({s}, seed {k}): {sorted(m)}')
    out('== 1. pooled validation accuracy (mean of the last 10 rounds), development seeds ' + ','.join(map(str, seeds)))
    cols = [(s, k) for s in SETTINGS for k in seeds]
    out(f'{"arm":22s} ' + ' '.join(f'{s[:6]}/s{k}' for s, k in cols) + '   pooled  collapse')
    for name, _ in ARMS:
        vals = [rows.get((name, s, k)) for s, k in cols]
        have = [v for v in vals if v is not None]
        pooled[name] = float(np.mean(have)) if len(have) == len(cols) else None
        c = coll.get(name, [])
        out(f'{name:22s} ' + ' '.join('   -    ' if v is None else f'{v:8.4f}' for v in vals) +
            f'   {"   -  " if pooled[name] is None else f"{pooled[name]:.4f}"}  {"none" if not c else c[:3]}')
    # bytes
    comm = {}
    out('\n== 3. accuracy vs bytes (validation; MB = 1e6 bytes, per round, mean over rounds and seeds)')
    out(f'{"arm":22s} {"setting":14s} {"pooled val":>10s} {"MB up":>8s} {"MB down":>8s} {"MB total":>8s} '
        f'{"up/M2":>6s} {"down/M2":>8s} {"total/M2":>8s}')
    per_tier = {}
    for s in SETTINGS:
        for name, ra in ARMS:
            got = [bytes_per_round(name, runs[(s, ra, k)]) for k in seeds if (s, ra, k) in runs]
            if not got:
                continue
            up, down = float(np.mean([g[0] for g in got])), float(np.mean([g[1] for g in got]))
            comm[(name, s)] = (up, down)
            per_tier[(name, s)] = {t: tuple(float(np.mean([g[2][t][i] for g in got if t in g[2]])) for i in (0, 1))
                                   for t in range(3) if any(t in g[2] for g in got)}
            v = [rows.get((name, s, k)) for k in seeds]
            pv = float(np.mean(v)) if all(x is not None for x in v) else None
            ref = comm.get((REF, s))
            out(f'{name:22s} {s:14s} {"-" if pv is None else f"{pv:.4f}":>10s} {up / 1e6:8.2f} {down / 1e6:8.2f} '
                f'{(up + down) / 1e6:8.2f} {"-" if not ref else f"{up / ref[0]:.2f}":>6s} '
                f'{"-" if not ref else f"{down / ref[1]:.2f}":>8s} '
                f'{"-" if not ref else f"{(up + down) / (ref[0] + ref[1]):.2f}":>8s}')
    out('\n   per tier, per client (bytes; FedHera M2 = its logged r_tot, rounds >= 1; FedPRISM analytic):')
    for s in SETTINGS:
        m2 = per_tier.get((REF, s), {})
        for name in ('fedprism_r16', 'fedprism_r32', 'fedprism_r64'):
            pt = per_tier.get((name, s))
            if not pt:
                continue
            for t, (u, d) in sorted(pt.items()):
                ref = m2.get(t)
                cmp = '' if ref is None else (f'  up {"<=" if u <= ref[0] else "> "} M2 ({ref[0]:,.0f}), '
                                              f'down {d - ref[1]:+,.0f} vs M2 ({100 * (d - ref[1]) / ref[1]:+.1f}%)')
                out(f'   {s:14s} {name:14s} {TIER_NAMES[t]:5s} up {u:>12,.0f}  down {d:>12,.0f}{cmp}')
    # verdicts
    out('\n== 2. pre-registered verdicts (docs/PRISM_R.md)')
    if problems:
        for p in problems:
            out('  ' + p)
        out('  VERDICTS WITHHELD: the pre-registered set of runs is not complete and consistent.')
        return 2

    def ok(name):
        return not coll.get(name)
    g = pooled['fedhera_prismagg_m2'] - pooled[REF]
    b1 = g > 0 and ok('fedhera_prismagg_m2')
    out(f'  B1  fedhera_prismagg_m2 - fedhera_m2 pooled val gain {g:+.4f}; collapse '
        f'{"none" if ok("fedhera_prismagg_m2") else "YES"} -> {"SUCCESS" if b1 else "NOT MET"}')
    for name in ('fedprism_r32', 'fedprism_r64'):
        d = pooled[name] - pooled[REF]
        v = d > 0 and ok(name)
        out(f'  B1b {name} - fedhera_m2 pooled val {d:+.4f}; collapse {"none" if ok(name) else "YES"} -> '
            f'{"SUCCESS" if v else "NOT MET"}')
    out('  B4 communication rule (recorded 2026-12-19): bytes UP per round <= FedHera M2\'s; down and total reported:')
    for name in ('fedprism_r16', 'fedprism_r32', 'fedprism_r64', 'fedhera_prismagg_m2'):
        res = []
        for s in SETTINGS:
            a, ref = comm.get((name, s)), comm.get((REF, s))
            if a and ref:
                tot = (a[0] + a[1]) / (ref[0] + ref[1])
                res.append(f'{s}: up {a[0] / ref[0]:.2f}x, down {a[1] / ref[1]:.2f}x, total {tot:.2f}x of M2 -> '
                           f'{"meets" if a[0] <= ref[0] else "DOES NOT meet"} the rule')
        out(f'    {name}: ' + '; '.join(res))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    ap.add_argument('--rounds', type=int, default=100)
    a = ap.parse_args(argv)
    return report(load_runs(a.paths, verbose=False), a.seeds, a.rounds)


if __name__ == '__main__':
    sys.exit(main())
