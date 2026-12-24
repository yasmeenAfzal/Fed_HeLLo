"""Development sweep D (CP-10d 0046, docs/SWEEP_D.md): configs, submit lines and the pre-registered report.
Reads log/ only (CPU, seconds); submits nothing.

  python scripts/analysis/sweep_d.py configs [--check]        # write / check the sweep configs (setting main)
  python scripts/analysis/sweep_d.py submit wave1 log/        # writes submit_sweep_d_wave1.sh and prints it
  python scripts/analysis/sweep_d.py report log/              # step H, step T, step C tables and the wave-2 choice
  python scripts/analysis/sweep_d.py submit wave2 log/        # after wave 1: the wave-2 lines for the chosen values
  python scripts/analysis/sweep_d.py report log/ --final      # after wave 2: the pre-registered decision
  python scripts/analysis/sweep_d.py hours wave1|wave2 log/   # runs, packed jobs, expected / reserved GPU-hours

Score of a run: the mean validation accuracy of its last 10 rounds (select_cp10.last10); collapse: any round > 2 with
val_stats.n_classes_pred == 1. Setting main (CIFAR-100, pat-10, RoC 6:3:1, layer budgets 6/9/12, 100 rounds).
"""
import argparse
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
CONF_DIR = REPO / 'config' / 'experiments' / 'fedprism_cp10' / 'main'
SETTING = 'main'
WAVE1_SEEDS = [0, 1, 2]
WAVE2_SEEDS = [15, 16, 17, 18, 19]   # amendment 2026-12-23 (CP-10d 0047): new development seeds, never used before
LRS = [0.005, 0.01, 0.02]          # FedHera's local learning rate grid (0.01: the current value of every arm)
BETAS = [0.0, 0.25, 0.5, 0.75]     # FedHera-D strength; 0 = the plain client
FAMILIES = {'fedhera_m2': "FedHera's sum", 'fedhera_prismagg_m2': 'PRISM (the frozen method)'}
HEADROOM = {'fedhera_m2_top': ('every client in the top tier (16, 64)', {'heterogeneous_group': '[0, 0, 1]'}),
            'fedhera_m2_top_iid': ('every client in the top tier, IID data', {'heterogeneous_group': '[0, 0, 1]',
                                                                             'iid': '1'})}
MARGIN = 0.010
ALPHA = 0.05      # amendment 2026-12-23: one-sided paired t-test over the wave-2 seeds
TIME = '07:00:00'


_TAG = {0.005: '005', 0.02: '02', 0.25: '025', 0.5: '05', 0.75: '075'}


def _tag(v):
    return _TAG[v]


def arm(family, lr=0.01, beta=0.0):
    """Config / result name: fedhera_m2, fedhera_m2_lr005, fedhera_prismagg_m2_d05, fedhera_m2_lr02_d025, ..."""
    return family + ('' if lr == 0.01 else f'_lr{_tag(lr)}') + ('' if beta == 0 else f'_d{_tag(beta)}')


def wave1_arms():
    out = list(HEADROOM)
    out += [arm('fedhera_m2', lr) for lr in LRS if lr != 0.01]                       # step T: FedHera's lr
    out += [arm(f, 0.01, b) for f in FAMILIES for b in BETAS if b > 0]               # step C: the 2 x 2, beta grid
    return out


def tree():
    """{file name: text} of every sweep config (all lr x beta combinations, so wave 2 needs no new file)."""
    files = {}
    for f in FAMILIES:
        for lr in LRS:
            for b in BETAS:
                name = arm(f, lr, b)
                if name == f:
                    continue                                                         # existing arm, unchanged
                body = [f"_base_ : ['./cp10_{f}.yaml']",
                        f'# CP-10d 0046 development sweep D (docs/SWEEP_D.md): {FAMILIES[f]}; only the keys below change.']
                if lr != 0.01:
                    body.append(f'local_lr: {lr}')
                if b > 0:
                    body.append(f'fedhera_d_beta: {b}')
                files[f'cp10_{name}.yaml'] = '\n'.join(body) + '\n'
    for name, (what, keys) in HEADROOM.items():
        body = ["_base_ : ['./cp10_fedhera_m2.yaml']",
                f'# CP-10d 0046 development sweep D, step H (headroom, not a method): FedHera M2 with {what}.']
        body += [f'{k}: {v}' for k, v in keys.items()]
        files[f'cp10_{name}.yaml'] = '\n'.join(body) + '\n'
    return files


def configs(check=False):
    bad = []
    for n, txt in sorted(tree().items()):
        p = CONF_DIR / n
        if check:
            if not p.exists() or p.read_text() != txt:
                bad.append(n)
        else:
            p.write_text(txt)
    if bad:
        print('MISMATCH: ' + ', '.join(bad))
        return 1
    print(f'OK {len(tree())} sweep configs in {CONF_DIR.relative_to(REPO)}')
    return 0


# ------------------------------------------------------------------------------------------------- scores
def scores(runs, arms, seeds):
    """{arm: {seed: score}}, collapse {arm: [..]}, problems [..] (missing / incomplete / no val)."""
    from select_cp10 import collapsed_rounds, last10
    sc, coll, prob = {}, {}, []
    for a in arms:
        for k in seeds:
            r = runs.get((SETTING, a, k))
            if r is None:
                prob.append(f'MISSING {a}/seed {k}')
                continue
            if not r['complete']:
                prob.append(f'INCOMPLETE {a}/seed {k} ({r["n_rounds"]}/{r["expected_rounds"]})')
                continue
            v = last10(r['ev'], 'val_acc')
            if v is None:
                prob.append(f'NO VAL {a}/seed {k}')
                continue
            sc.setdefault(a, {})[k] = v
            c = collapsed_rounds(r['ev'])
            if c:
                coll.setdefault(a, []).extend(f'seed {k}/round {t}' for t in c)
    return sc, coll, prob


def pooled(sc, a, seeds):
    v = [sc.get(a, {}).get(k) for k in seeds]
    return None if any(x is None for x in v) else float(np.mean(v))


def device_problems(runs, arms, seeds):
    out = []
    for k in seeds:
        ms = {runs[(SETTING, a, k)]['model'] for a in arms if (SETTING, a, k) in runs}
        if len(ms) > 1:
            out.append(f'seed {k}: runs on several device models {sorted(ms)}')
    return out


def cost(runs, a, seeds):
    """Mean per round over the arm's runs: MB up, MB down (+ FedHera-D extra), round time (s), peak GB."""
    up, down, extra, secs, peak = [], [], [], [], []
    for k in seeds:
        r = runs.get((SETTING, a, k))
        if r is None:
            continue
        for row in r['rounds']:
            up.append(row.get('bytes_up', 0) / 1e6)
            down.append(row.get('bytes_down', 0) / 1e6)
            extra.append(((row.get('fedhera_d') or {}).get('bytes_down_extra') or 0) / 1e6)
            secs.append((row.get('times_s') or {}).get('round', float('nan')))
            for ph in ((row.get('mem') or {}).get('phases') or {}).values():
                peak.append(ph.get('peak_reserved_gb', 0.0))
    f = (lambda v: float(np.nanmean(v)) if v else float('nan'))
    return f(up), f(down), f(extra), f(secs), (max(peak) if peak else float('nan'))


def choose(sc, coll, candidates, seeds, tie_order):
    """argmax pooled score over candidates without collapse; ties (within 1e-9) go to the earlier in tie_order."""
    best = None
    for a in sorted(candidates, key=tie_order.index):
        p = pooled(sc, a, seeds)
        if p is None or a in coll:
            continue
        if best is None or p > best[1] + 1e-9:
            best = (a, p)
    return best


def wave1_choice(runs, out=print):
    """Pre-registered wave-1 choices: lr_F (FedHera's lr), beta_F (FedHera-D), beta_P (PRISM-D); None if WITHHELD."""
    need = ['fedhera_m2', 'fedhera_prismagg_m2'] + wave1_arms()
    sc, coll, prob = scores(runs, need, WAVE1_SEEDS)
    prob += device_problems(runs, need, WAVE1_SEEDS)
    lr_c = [arm('fedhera_m2', lr) for lr in [0.01, 0.005, 0.02]]
    bf_c = [arm('fedhera_m2', 0.01, b) for b in BETAS]
    bp_c = [arm('fedhera_prismagg_m2', 0.01, b) for b in BETAS]
    if prob:
        for p in prob:
            out('  ' + p)
        out('  -> wave-1 choice WITHHELD (every wave-1 run must exist, be complete and pair on one device model)')
        return None, sc, coll
    lr_f = choose(sc, coll, lr_c, WAVE1_SEEDS, lr_c)
    b_f = choose(sc, coll, bf_c, WAVE1_SEEDS, bf_c)
    b_p = choose(sc, coll, bp_c, WAVE1_SEEDS, bp_c)
    lrv = {arm('fedhera_m2', lr): lr for lr in LRS}
    bv = {arm(f, 0.01, b): b for f in FAMILIES for b in BETAS}
    return {'lr_F': lrv[lr_f[0]], 'beta_F': bv[b_f[0]], 'beta_P': bv[b_p[0]]}, sc, coll


def wave2_arms(ch):
    lr = ch['lr_F']
    return [arm('fedhera_m2', lr), arm('fedhera_m2', lr, ch['beta_F']), arm('fedhera_prismagg_m2', lr),
            arm('fedhera_prismagg_m2', lr, ch['beta_P'])]


def report(runs, final=False, out=print):
    out('== Sweep D (docs/SWEEP_D.md), setting main, validation; score = mean val acc of the last 10 rounds')
    ch, sc, coll = wave1_choice(runs, out)
    s1 = WAVE1_SEEDS

    def row(a, ref=None, seeds=s1):
        p = pooled(sc, a, seeds)
        per = ' '.join('  -   ' if sc.get(a, {}).get(k) is None else f'{sc[a][k]:.4f}' for k in seeds)
        g = '' if ref is None or p is None or pooled(sc, ref, seeds) is None else f'{p - pooled(sc, ref, seeds):+.4f}'
        up, down, extra, secs, peak = cost(runs, a, seeds)
        out(f'  {a:30s} {per}  {"   -  " if p is None else f"{p:.4f}"}  {g:>8s}  {up:7.2f} {down:7.2f} '
            f'{extra:6.2f} {secs:7.1f} {peak:6.1f}  {",".join(coll.get(a, [])) or "none"}')

    hdr = (f'  {"arm":30s} ' + ' '.join(f'  s{k}  ' for k in s1) + '  pooled  vs ref    MB up MB down '
           'MB +D  s/round peakGB  collapse')
    out('\n-- step H (headroom; not a method): reference fedhera_m2')
    out(hdr)
    for a in ['fedhera_m2'] + list(HEADROOM):
        row(a, 'fedhera_m2')
    for a in HEADROOM:
        p, r = pooled(sc, a, s1), pooled(sc, 'fedhera_m2', s1)
        if p is not None and r is not None:
            out(f'  {a}: {100 * (p - r):+.2f} points over fedhera_m2. A {5:d}-point gain over fedhera_m2 needs at least '
                f'that much headroom; this arm is {"ABOVE" if p - r >= 0.05 else "BELOW"} 5 points.')
    out("\n-- step T (FedHera's local lr, equal tuning): reference fedhera_m2 (lr 0.01)")
    out(hdr)
    for lr in LRS:
        row(arm('fedhera_m2', lr), 'fedhera_m2')
    out('\n-- step C (2 x 2 at lr 0.01: client plain / FedHera-D x server FedHera sum / PRISM): reference fedhera_m2')
    out(hdr)
    for f in FAMILIES:
        for b in BETAS:
            row(arm(f, 0.01, b), 'fedhera_m2')
    out('  attribution at each beta (pooled, seeds ' + ','.join(map(str, s1)) + '):')
    base = pooled(sc, 'fedhera_m2', s1)
    for b in BETAS[1:]:
        fd, pp, pd = (pooled(sc, arm('fedhera_m2', 0.01, b), s1), pooled(sc, 'fedhera_prismagg_m2', s1),
                      pooled(sc, arm('fedhera_prismagg_m2', 0.01, b), s1))
        if None in (base, fd, pp, pd):
            out(f'    beta {b}: incomplete')
            continue
        out(f'    beta {b}: client alone {100 * (fd - base):+.2f}, server alone {100 * (pp - base):+.2f}, both '
            f'{100 * (pd - base):+.2f}, interaction {100 * (pd - fd - pp + base):+.2f} points')
    if ch is None:
        return None
    out(f'\n-- wave-1 choice (pre-registered): lr_F = {ch["lr_F"]}, beta_F = {ch["beta_F"]} (FedHera-D), '
        f'beta_P = {ch["beta_P"]} (PRISM-D)')
    out(f'   wave-2 arms (seeds {",".join(map(str, WAVE2_SEEDS))}): ' + ', '.join(dict.fromkeys(wave2_arms(ch))))
    if not final:
        return ch
    w2 = list(dict.fromkeys(wave2_arms(ch)))
    sc2, coll2, prob2 = scores(runs, w2, WAVE2_SEEDS)
    prob2 += device_problems(runs, w2, WAVE2_SEEDS)
    out(f'\n-- wave 2 (decision seeds {",".join(map(str, WAVE2_SEEDS))}, every arm run fresh on them)')
    if prob2:
        for p in prob2:
            out('  ' + p)
        out('  -> decision WITHHELD')
        return None
    fh_plain, fh_d, pr_plain, pr_d = wave2_arms(ch)
    cand = pr_d
    fb = max([fh_plain, fh_d], key=lambda a: pooled(sc2, a, WAVE2_SEEDS))
    for a in w2:
        p = pooled(sc2, a, WAVE2_SEEDS)
        out(f'  {a:30s} ' + ' '.join(f'{sc2[a][k]:.4f}' for k in WAVE2_SEEDS) + f'  {p:.4f}  '
            f'{",".join(coll2.get(a, [])) or "no collapse"}')
    g = pooled(sc2, cand, WAVE2_SEEDS) - pooled(sc2, fb, WAVE2_SEEDS)
    gs = pooled(sc2, pr_d, WAVE2_SEEDS) - pooled(sc2, fh_d, WAVE2_SEEDS)
    t, p = paired_t(sc2, cand, fb, WAVE2_SEEDS)
    ok = g >= MARGIN and p < ALPHA and cand not in coll2
    out(f'  candidate {cand} - strongest FedHera arm {fb}: {100 * g:+.2f} points (margin {100 * MARGIN:.1f}); '
        f'one-sided paired t = {t:.3f}, p = {p:.4f} (needs < {ALPHA})')
    out(f'  server part (each family at its own chosen beta): {pr_d} - {fh_d}: {100 * gs:+.2f} points')
    if cand == 'fedhera_prismagg_m2':
        out('  -> the chosen PRISM arm is the frozen method itself: NO CHANGE; Stage D goes ahead as frozen')
    elif ok:
        out(f'  -> ADOPT {cand} as the method for a dated Stage D amendment (docs/SWEEP_D.md "After the sweep")')
    else:
        out('  -> NOT ADOPTED: the frozen method stays; this result is reported')
    return ch


def paired_t(sc, a, b, seeds):
    """One-sided paired t-test of a > b over the seeds: (t, p), df = n - 1. Zero spread: p 0 if the mean
    difference is > 0, else 1."""
    from scipy.stats import t as student_t
    d = np.asarray([sc[a][k] - sc[b][k] for k in seeds], dtype=float)
    sd = float(d.std(ddof=1))
    if sd == 0:
        return (float('inf') if d.mean() > 0 else float('-inf')), (0.0 if d.mean() > 0 else 1.0)
    t = float(d.mean() / (sd / np.sqrt(len(d))))
    return t, float(student_t.sf(t, len(d) - 1))


def _hours(t):
    h, m, s = (int(x) for x in t.split(':'))
    return h + m / 60 + s / 3600


def run_hours(runs, a):
    """Measured wall hours of one complete run of `a`'s plain family arm (fedhera_m2 or fedhera_prismagg_m2) on
    setting main, mean over its runs: the sum of rounds.jsonl times_s.round. None without such runs."""
    fam = 'fedhera_prismagg_m2' if a.startswith('fedhera_prismagg_m2') else 'fedhera_m2'
    v = [sum((r.get('times_s') or {}).get('round', 0.0) for r in run['rounds']) / 3600.0
         for (s, arm_, _), run in runs.items() if s == SETTING and arm_ == fam and run['complete'] and run['rounds']]
    return (float(np.mean(v)), fam, len(v)) if v else (None, fam, 0)


def hours(runs, wave, out=print):
    """Runs, packed jobs (2 arms per job, per seed) and GPU-hours of a wave: expected = per job the longer of its
    two runs' measured family times (they share one GPU); reserved = jobs x TIME. Before wave 1 is complete the wave-2
    arms are not known: the bound with 4 distinct arms is printed."""
    if wave == 'wave1':
        arms, seeds, note = wave1_arms(), WAVE1_SEEDS, ''
    else:
        ch, _, _ = wave1_choice(runs, out=lambda x: None)
        if ch is None:
            arms, note = ['fedhera_m2_x', 'fedhera_m2_d_x', 'fedhera_prismagg_m2_x', 'fedhera_prismagg_m2_d_x'], \
                ' (wave 1 not complete: bound with 4 distinct arms)'
        else:
            arms, note = list(dict.fromkeys(wave2_arms(ch))), ''
        seeds = WAVE2_SEEDS
    per_job = [arms[i:i + 2] for i in range(0, len(arms), 2)]
    jobs = len(per_job) * len(seeds)
    exp, missing = 0.0, set()
    for pair in per_job:
        hs = []
        for a in pair:
            h, fam, _ = run_hours(runs, a)
            if h is None:
                missing.add(fam)
            hs.append(h or 0.0)
        exp += max(hs) * len(seeds)
    out(f'{wave}{note}: {len(arms)} arms x {len(seeds)} seeds = {len(arms) * len(seeds)} runs, {jobs} packed jobs '
        f'(2 arms per GPU); reserved {jobs * _hours(TIME):.1f} GPU-h at TIME={TIME}; expected '
        + (f'{exp:.1f} GPU-h (from the measured run times of the plain arms in log/)' if not missing else
           f'n/a (no complete {", ".join(sorted(missing))} run on setting main in log/)'))
    return len(arms) * len(seeds), jobs, (None if missing else exp), jobs * _hours(TIME)


def submit_lines(runs, arms, seeds):
    from cp10_runs import is_paired
    from gpu_of_group import models
    lines, notes, alt = [], [], 0
    qidx = defaultdict(int)   # CP-10d 0051
    for k in seeds:
        need = []
        for a in arms:
            r = runs.get((SETTING, a, k))
            if r is not None and r['complete'] and is_paired(r):
                continue
            need.append(a)
        if not need:
            continue
        m = models(runs, SETTING, k)
        if len(m) > 1:
            raise SystemExit(f'!! ({SETTING}, seed {k}) already has runs on {m}: resolve before submitting')
        gpu = m[0] if m else ['L40S', 'RTX6000'][alt % 2]
        if not m:
            alt += 1
            notes.append(f'seed {k}: no existing runs, device model {gpu} (alternating)')
        for i in range(0, len(need), 2):   # PACK=1 holds at most 2 arms per job (aoraki_gpu_nodes.conf MAX_PACK)
            # CP-10d 0051: QOS_INDEX = the job's index among this file's jobs on its model (QOS round-robin)
            lines.append(f'bash scripts/sbatch/submit_cp10.sh GPU={gpu} SETTING={SETTING} SEED={k} '
                         f'ARMS={":".join(need[i:i + 2])} TIME={TIME} PACK=1 QOS_INDEX={qidx[gpu]}')
            qidx[gpu] += 1
    return lines, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('configs')
    c.add_argument('--check', action='store_true')
    s = sub.add_parser('submit')
    s.add_argument('wave', choices=['wave1', 'wave2'])
    s.add_argument('paths', nargs='+')
    r = sub.add_parser('report')
    r.add_argument('paths', nargs='+')
    r.add_argument('--final', action='store_true')
    h = sub.add_parser('hours')
    h.add_argument('wave', choices=['wave1', 'wave2'])
    h.add_argument('paths', nargs='+')
    a = ap.parse_args(argv)
    if a.cmd == 'configs':
        return configs(a.check)
    from cp10_runs import load_runs
    runs = load_runs(a.paths, verbose=False)
    if a.cmd == 'report':
        report(runs, a.final)
        return 0
    if a.cmd == 'hours':
        hours(runs, a.wave)
        return 0
    if a.wave == 'wave1':
        arms = wave1_arms()
        seeds = WAVE1_SEEDS
    else:
        ch, _, _ = wave1_choice(runs, out=lambda x: print(x, file=sys.stderr))
        if ch is None:
            return 2
        arms, seeds = list(dict.fromkeys(wave2_arms(ch))), WAVE2_SEEDS
    lines, notes = submit_lines(runs, arms, seeds)
    for n in notes:
        print('# ' + n, file=sys.stderr)
    out = Path(f'submit_sweep_d_{a.wave}.sh')
    out.write_text(''.join(x + '\n' for x in lines))
    print('\n'.join(lines))
    print(f'== {len(lines)} lines written to {out} (run it with: bash {out})', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
