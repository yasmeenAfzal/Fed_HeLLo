"""CP-10d 0019: local-epoch drift sweep for fedhello, FedHera, FedPRISM and FedPRISM-D, as pre-registered in
docs/PRISM.md "Drift sweep" (2026-12-14, before any run).

Usage:
  # 1) after the S2/S2b selection and the FedPRISM-D beta step are final: the arms and the planner command
  python scripts/analysis/drift_sweep.py arms --base s2b --beta 05 [--seeds 0] [--with-prismagg] [--model L40S]
  # 2) once the runs exist: the descriptive table and the answers to Q1-Q4
  python scripts/analysis/drift_sweep.py report log/ --base s2b --beta 05 [--seeds 0]

Arms (per E in 1, 3, 5, 7; settings sweep_E<E>, drift metrics on): fedhello; fedhera_m1 (FedHera port, matched
upload); FedPRISM = the frozen base (`select_cp10.py --protocol s2j`: S2j if accepted, else S2; S2: config
fedprism, counted as fedprism_s2); FedPRISM-D = that base's D arm with the beta chosen by `--protocol prism_d_beta`
(prism_d_beta_s2b, prism_d_beta_s2j). --with-prismagg adds FedHera + PRISM aggregation on the same base (secondary).
Every number is read from the logs. Seed 0 only (the pre-registered sweep): no effect size and no significance is
claimed; every statement printed is descriptive. rel_drift_* are descriptive only, with the bias stated (the oracle
is the uncorrected client: any client-side correction, FedPRISM-D's included, raises it by construction; for
FedHera every layer is eligible, so rel_drift_trained = rel_drift_all and is not comparable with the partial-layer
arms' rel_drift_trained).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import jl, load_runs  # noqa: E402
from fedprism_d_check import early_single_class, last10, staleness  # noqa: E402

ES = (1, 3, 5, 7)
BETAS = ('025', '05', '075', '09')


def arm_names(base, beta, with_prismagg=False):
    """[(config arm, arm as counted in the logs, role)]."""
    if base not in ('s2', 's2b', 's2j'):
        raise ValueError("--base must be s2, s2b or s2j")
    if beta not in BETAS:
        raise ValueError(f'--beta must be one of {BETAS}')
    if base == 's2':
        out = [('fedhello', 'fedhello', 'fedhello'), ('fedhera_m1', 'fedhera_m1', 'FedHera'),
               ('fedprism', 'fedprism_s2', 'FedPRISM'), (f'fedprism_d_b{beta}', f'fedprism_d_b{beta}', 'FedPRISM-D')]
        pa = 'fedhera_prismagg_m1'
    else:
        out = [('fedhello', 'fedhello', 'fedhello'), ('fedhera_m1', 'fedhera_m1', 'FedHera'),
               (f'fedprism_{base}', f'fedprism_{base}', 'FedPRISM'),
               (f'fedprism_{base}_d_b{beta}', f'fedprism_{base}_d_b{beta}', 'FedPRISM-D')]
        pa = f'fedhera_prismagg_{base}_m1'
    if with_prismagg:
        out.append((pa, pa, 'FedHera+PRISM-agg'))
    return out


def run_metrics(run):
    rows = jl(Path(run['path']) / 'drift.jsonl')

    def m(f):
        v = [f(r) for r in rows]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None
    return {
        'g_1mcos': m(lambda r: (r.get('global_drift') or {}).get('one_minus_cos')),
        'g_rel': m(lambda r: (r.get('global_drift') or {}).get('rel_err')),
        'agg_rel': m(lambda r: (r.get('agg_err') or {}).get('rel_err')),
        'rel_tr': m(lambda r: r.get('mean_rel_drift_trained')),
        'rel_all': m(lambda r: r.get('mean_rel_drift_all')),
        'disp': m(lambda r: r.get('mean_dispersion')),
        'val': last10(run, 'val_acc'),
        'collapse': early_single_class(run),
        'stale': staleness(run),
        'n_drift': len(rows),
        'complete': run['complete'],
        'model': run['model'],
    }


def collect(runs, base, beta, seeds, with_prismagg=False):
    """{(E, role, seed): metrics}, plus the list of missing (E, config arm, seed)."""
    out, missing = {}, []
    for E in ES:
        for cfg_arm, arm, role in arm_names(base, beta, with_prismagg):
            for s in seeds:
                r = runs.get((f'sweep_E{E}', arm, s))
                if r is None or not r['complete']:
                    missing.append((E, cfg_arm, s, 'missing' if r is None else 'incomplete'))
                    continue
                out[(E, role, s)] = run_metrics(r)
    return out, missing


def answers(data, roles, seeds):
    """Descriptive answers to Q1-Q4 (no significance; seed 0)."""
    lines = []

    def mean_over_seeds(E, role, key):
        v = [data[(E, role, s)][key] for s in seeds if (E, role, s) in data and data[(E, role, s)][key] is not None]
        return float(np.mean(v)) if v else None
    lines.append('Q1 global_drift (1 - cos, mean over rounds) against E:')
    for role in roles:
        ys = [mean_over_seeds(E, role, 'g_1mcos') for E in ES]
        if any(y is None for y in ys):
            lines.append(f'  {role:18s} incomplete: ' + ' '.join('n/a' if y is None else f'{y:.4f}' for y in ys))
            continue
        mono = all(b >= a for a, b in zip(ys, ys[1:]))
        lines.append(f'  {role:18s} ' + ' '.join(f'{y:.4f}' for y in ys)
                     + f'  non-decreasing in E: {"yes" if mono else "no"}; E7 - E1 = {ys[-1] - ys[0]:+.4f}')
    lines.append('Q1b each arm vs fedhello, global_drift lower at every E: ')
    for role in roles:
        if role == 'fedhello':
            continue
        pairs = [(mean_over_seeds(E, role, 'g_1mcos'), mean_over_seeds(E, 'fedhello', 'g_1mcos')) for E in ES]
        if any(a is None or b is None for a, b in pairs):
            lines.append(f'  {role:18s} n/a (missing runs)')
            continue
        lines.append(f'  {role:18s} ' + ' '.join(f'E{E}:{"lower" if a < b else "not lower"}'
                                                  for E, (a, b) in zip(ES, pairs)))
    lines.append('Q2 share of the global error that is aggregation error (agg_err rel / global rel), mean over rounds:')
    for role in roles:
        v = []
        for E in ES:
            a, g = mean_over_seeds(E, role, 'agg_rel'), mean_over_seeds(E, role, 'g_rel')
            v.append(None if a is None or not g else a / g)
        lines.append(f'  {role:18s} ' + ' '.join('n/a' if x is None else f'E{E}:{x:.3f}' for E, x in zip(ES, v)))
    lines.append('Q3 arms ordered by val accuracy (last 10 rounds), per E:')
    for E in ES:
        v = [(mean_over_seeds(E, r, 'val'), r) for r in roles]
        v = [(a, r) for a, r in v if a is not None]
        lines.append(f'  E{E}: ' + ' > '.join(f'{r} {a:.4f}' for a, r in sorted(v, reverse=True)))
    lines.append('Q4 early single-class collapse (evaluated rounds 1-20 with one predicted class), per E:')
    for role in roles:
        c = []
        for E in ES:
            rr = [data[(E, role, s)]['collapse'] for s in seeds if (E, role, s) in data]
            c.append('n/a' if not rr else ('yes' if any(rr) else 'no'))
        lines.append(f'  {role:18s} ' + ' '.join(f'E{E}:{x}' for E, x in zip(ES, c)))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('arms', 'report'):
        p = sub.add_parser(name)
        if name == 'report':
            p.add_argument('paths', nargs='+')
        p.add_argument('--base', required=True, choices=('s2', 's2b', 's2j'))
        p.add_argument('--beta', required=True, choices=BETAS)
        p.add_argument('--seeds', nargs='+', type=int, default=[0])
        p.add_argument('--with-prismagg', action='store_true')
        if name == 'arms':
            p.add_argument('--model', default='L40S', help='one device model for every E (the sweep compares across E)')
    a = ap.parse_args()
    names = arm_names(a.base, a.beta, a.with_prismagg)
    if a.cmd == 'arms':
        arms = ':'.join(c for c, _, _ in names)
        groups = ' '.join(f'sweep_E{E}:' + ','.join(map(str, a.seeds)) for E in ES)
        print(f'arms: {arms}')
        print('Planner (prints the submit commands; run cp10_memcheck on a sweep setting before packing, the drift '
              'oracle adds a model copy):')
        print(f'  python scripts/analysis/plan_cp10_hours.py --groups {groups} --arms {arms} --pack --measured log/ '
              f'--models {a.model}')
        print('One device model for all four E, so E is not confounded with the device: pass the model of the sweep_E5 '
              'beta-step runs (the planner keeps the model of a group that already has paired runs, so check that '
              'every group prints the same model). Without a measured sweep run the planner uses its flagged '
              '03:00:00 default; measure first (fedhera_smoke / prism_d_smoke give per-round times).')
        print('Arms already run in a sweep setting (e.g. FedPRISM-D seed 0 of sweep_E5 from the beta step, or '
              'fedhello) are reused: add --only-missing.')
        return
    runs = load_runs(a.paths, verbose=False)
    data, missing = collect(runs, a.base, a.beta, a.seeds, a.with_prismagg)
    roles = [r for _, _, r in names]
    cols = ('g_1mcos', 'g_rel', 'agg_rel', 'rel_tr', 'rel_all', 'disp', 'val', 'stale')
    print(f'{"E":>2s} {"arm":18s} {"seed":>4s} ' + ' '.join(f'{c:>9s}' for c in cols) + '  collapse  gpu')
    for (E, role, s), d in sorted(data.items(), key=lambda kv: (kv[0][0], roles.index(kv[0][1]), kv[0][2])):
        print(f'{E:2d} {role:18s} {s:4d} ' + ' '.join('      n/a' if d[c] is None else f'{d[c]:9.4f}' for c in cols)
              + f'  {"r" + ",".join(map(str, d["collapse"])) if d["collapse"] else "-":8s}  {d["model"]}')
    gpus = sorted(set(d['model'] for d in data.values()))
    if len(gpus) > 1:
        print(f'WARNING: runs on more than one device model ({", ".join(gpus)}); the sweep is descriptive only')
    for E, arm, s, why in missing:
        print(f'MISSING: sweep_E{E} {arm} seed {s} ({why})')
    print()
    for line in answers(data, roles, a.seeds):
        print(line)
    print('\nDescriptive only, seed(s) ' + ', '.join(map(str, a.seeds)) + ': no significance. rel_tr / rel_all: the '
          'oracle is the uncorrected client, so client-side corrections raise them by construction; FedHera trains '
          'every layer, so its rel_tr is over all modules. stale = mean cos(u_t-1, applied_t), FedPRISM-D only.')


if __name__ == '__main__':
    main()
