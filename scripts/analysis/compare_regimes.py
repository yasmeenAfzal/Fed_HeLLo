"""Head-regime comparison (CP-10d 0015, pre-registered in docs/PRISM.md "Head regime"): the classifier head frozen
at its initialisation (aggregate_head false, every run before 0015) vs aggregated (settings <s>_headagg).

Usage:
  python scripts/analysis/compare_regimes.py log/ [--settings main budget_3_6_12 k5]

R1  per arm and setting: paired by seed (same device model, both complete, 0007c flags), headagg - frozen in test
    accuracy (mean of the last 10 rounds): mean, sd, bootstrap 95% CI, two-sided paired t p, Holm across the
    settings within the arm. Direction is not assumed (two-sided); no margin is applied.
R2  per arm and regime: runs with early collapse (min distinct predicted classes <= 3 in rounds 1-20, val_stats),
    as in explore_collapse.py E1.
R3  inside the headagg regime: the primary claim FedPRISM vs Fed-HeLLo with the SAME bar as the frozen regime
    (margin >= 1 point, one-sided paired t with Holm across the headagg settings, bootstrap CI > 0), as its own
    family. The two regimes are never pooled.
Both metrics are shown where relevant; every verdict uses the last-10 mean.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import significance as sig  # noqa: E402
from cp10_runs import FEDPRISM, load_runs  # noqa: E402
from explore_collapse import early_min_classes  # noqa: E402

ARMS = ['fedhello', 'fedhello_fedavgm_m05', 'fedhello_fedavgm_m09', FEDPRISM, 'fedprism_s2b', 'fedprism_nokalman']
SUFFIX = '_headagg'


def two_sided_t(v):
    v = np.asarray(v, dtype=float)
    if v.size < 2 or v.std(ddof=1) == 0:
        return None
    from scipy.stats import t as _t
    tt = v.mean() / (v.std(ddof=1) / np.sqrt(v.size))
    return float(2 * _t.sf(abs(tt), v.size - 1))


def regime_pairs(by, s, arm):
    """{seed: headagg - frozen} for one arm and base setting, with the same pairing rules as significance.paired."""
    frz, agg = by.get(s, {}), by.get(s + SUFFIX, {})
    R = {(('a' if src is agg else 'f'), k): r for src in (frz, agg) for (x, k), r in src.items() if x == arm}
    return sig.paired(R, 'a', 'f')


def report(by, settings, out=print):
    res = {}
    out('== R1 head regime: headagg - frozen, test accuracy (last-10 mean), paired by seed; two-sided, Holm across '
        'settings within each arm')
    for arm in ARMS:
        rows = {s: regime_pairs(by, s, arm) for s in settings}
        ps = [two_sided_t(list(rows[s][0].values())) for s in settings]
        adj = sig.holm([p if p is not None else 1.0 for p in ps])
        for s, p, pa in zip(settings, ps, adj):
            d, skipped = rows[s]
            v = list(d.values())
            if not v:
                if skipped:
                    out(f'  {arm:26s} {s:14s} no pairs ({skipped})')
                continue
            lo, hi = sig.bootstrap_ci(np.array(v))
            sd = f'{np.std(v, ddof=1):.4f}' if len(v) > 1 else '-'
            out(f'  {arm:26s} {s:14s} n={len(v)} mean {np.mean(v):+.4f} sd {sd} CI [{sig._f(lo)}, {sig._f(hi)}] '
                f'p {"-" if p is None else f"{p:.3g}"} p_holm {"-" if p is None else f"{pa:.3g}"}'
                + (f'  skipped {skipped}' if skipped else ''))
            res[(arm, s)] = {'d': v, 'p': p, 'p_holm': pa if p is not None else None, 'ci': (lo, hi)}
    out('== R2 early collapse (min distinct predicted classes <= 3 in rounds 1-20): frozen | headagg')
    for arm in ARMS:
        for s in settings:
            cnt = []
            for ss in (s, s + SUFFIX):
                mc = [early_min_classes(r, 1, 20) for (x, _), r in by.get(ss, {}).items() if x == arm and r['complete']]
                mc = [m for m in mc if m is not None]
                cnt.append((sum(m <= 3 for m in mc), len(mc)))
            if any(n for _, n in cnt):
                out(f'  {arm:26s} {s:14s} {cnt[0][0]}/{cnt[0][1]} | {cnt[1][0]}/{cnt[1][1]}')
                res[(arm, s, 'collapse')] = cnt
    agg_settings = [s + SUFFIX for s in settings]
    rows, pooled, skipped = sig.claim(by, FEDPRISM, sig.REFERENCE, settings=agg_settings)
    out(f'== R3 headagg regime, primary bar (own Holm family over {agg_settings}): {FEDPRISM} vs {sig.REFERENCE}')
    for s in agg_settings:
        r = rows[s]
        out(f'  {s:22s} n={r["n"]} mean {sig._f(r["mean"])} p_holm {sig._f(r["p_holm"], ".3g")} '
            f'CI [{sig._f(r["ci_lo"])}, {sig._f(r["ci_hi"])}] -> {r["verdict"]}')
    res['R3'] = rows
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--settings', nargs='*', default=['main', 'budget_3_6_12', 'k5'])
    a = ap.parse_args()
    report(sig.by_setting_of(load_runs(a.paths, verbose=False)), a.settings)


if __name__ == '__main__':
    main()
