"""EXPLORATORY (CP-10d 0014, not confirmatory): early single-class collapse across arms, from existing logs only.
Nothing here is pre-registered, chooses anything, or is a result for the method comparison; every printed line says
EXPLORATORY.

Usage:
  python scripts/analysis/explore_collapse.py log/ [--settings main budget_3_6_12 k5 r500] [--window 1 20]
         [--classes 3] [--dominant 0.9]

E1  per (setting, arm): runs whose minimum number of distinct predicted classes (val_stats, else test_stats) over
    rounds lo..hi (0-based, inclusive) is <= --classes ("early collapse"); and the paired final difference vs
    fedhello of the same (setting, seed) (test accuracy, mean of the last 10 rounds), separately for collapsed and
    non-collapsed runs.
E2  per (setting, arm), rounds lo..hi: fraction of layer-rounds (C >= 1) whose blend has one dominant client
    (largest final weight > --dominant), and the fraction with C = 1 (where any estimator has weight 1). Weights
    as logged (CP-10d 0013 on) or recomputed (scripts/analysis/diagnose_budget.py: weight_rows); Kalman arms are
    described by their blend weights, before the temporal stage.
E3  head frozen at its random initialisation (bug 4.8: the head is never aggregated): head_change_norm per run
    (0 = the global head never moved), and, collapsed vs non-collapsed runs, the mean val logit norm and mean
    predictive entropy over rounds lo..hi and over the last 10 rounds. The logs hold no predicted-class histogram,
    so class-prior drift is shown only through these proxies (distinct classes, entropy, logit norm).
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import is_paired, jl, load_runs  # noqa: E402
from diagnose_budget import weight_rows  # noqa: E402

TAG = 'EXPLORATORY'


def _stats(run):
    key = 'val_stats' if any(e.get('val_stats') for e in run['ev']) else 'test_stats'
    return key, {e['round']: e[key] for e in run['ev'] if e.get(key)}


def last10(run, key='test_acc'):
    v = [e[key] for e in run['ev'] if e.get(key) is not None]
    return float(np.mean(v[-10:])) if v else None


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def f(x, fm='.3f'):
    return '-' if x is None else format(x, fm)


def early_min_classes(run, lo, hi):
    _, st = _stats(run)
    v = [s.get('n_classes_pred') for t, s in st.items() if lo <= t <= hi and s.get('n_classes_pred') is not None]
    return min(v) if v else None


def explore(R, settings, lo, hi, kcls, dom, out=print):
    groups = defaultdict(dict)
    for (s, a, k), r in R.items():
        if settings is None or s in settings:
            groups[s][(a, k)] = r
    res = {}
    for s in sorted(groups):
        G = groups[s]
        arms = sorted({a for a, _ in G}, key=lambda a: (a != 'fedhello', a))
        out(f'\n[{TAG}] ######## setting {s}: arms {arms}; window rounds {lo}-{hi}; collapse = min distinct classes '
            f'<= {kcls}')
        out(f'[{TAG}] E1  {"arm":26s} {"collapsed":>10s}  {"diff vs fedhello | collapsed":>30s}  '
            f'{"| not collapsed":>26s}  seeds collapsed (min classes)')
        for a in arms:
            runs = {k: r for (x, k), r in G.items() if x == a}
            mc = {k: early_min_classes(r, lo, hi) for k, r in runs.items()}
            col = sorted(k for k, m in mc.items() if m is not None and m <= kcls)
            known = [k for k, m in mc.items() if m is not None]
            d = {}
            for k, r in runs.items():
                fh = G.get(('fedhello', k))
                if fh is not None and a != 'fedhello' and last10(r) is not None and last10(fh) is not None:
                    d[k] = last10(r) - last10(fh)
            dc, dn = [d[k] for k in d if k in col], [d[k] for k in d if k not in col and k in known]
            ms = lambda v: '-' if not v else f'{np.mean(v):+.4f} (n={len(v)})'  # noqa: E731
            out(f'[{TAG}] E1  {a:26s} {len(col):>4d} / {len(known):<4d}  {ms(dc):>30s}  {ms(dn):>26s}  '
                + ', '.join(f's{k} ({mc[k]})' for k in col))
            res[(s, a)] = {'collapsed': col, 'n': len(known), 'd_col': dc, 'd_non': dn, 'min_classes': mc}
        out(f'[{TAG}] E2  {"arm":26s} {"layer-rounds":>12s} {"w_max>" + str(dom):>10s} {"C=1":>6s} '
            f'{"w_max>dom & C>=2":>16s}  weights')
        for a in arms:
            wl, src = [], set()
            for (x, k), r in G.items():
                if x != a:
                    continue
                rows, sr = weight_rows(r, jl(Path(r['path']) / 'layers.jsonl'))
                src.add(sr)
                wl += [q for q in rows if lo <= q['round'] <= hi and q.get('C', 0) >= 1]
            wm = [q for q in wl if q.get('w_max') is not None]
            frac_dom = f(mean([q['w_max'] > dom for q in wm]) if wm else None)
            frac_c1 = f(mean([q['C'] == 1 for q in wl]) if wl else None)
            frac_dom2 = f(mean([q['w_max'] > dom and q['C'] >= 2 for q in wm]) if wm else None)
            out(f'[{TAG}] E2  {a:26s} {len(wl):>12d} {frac_dom:>10s} {frac_c1:>6s} {frac_dom2:>16s}  '
                + '/'.join(sorted(src)))
            res[(s, a)]['E2'] = mean([q['w_max'] > dom for q in wm]) if wm else None
        out(f'[{TAG}] E3  {"arm":26s} {"head moved":>10s}  {"logit norm early / last10":>26s} (collapsed | not)  '
            f'{"entropy early / last10":>24s} (collapsed | not)')
        for a in arms:
            hc, ln, en = [], {True: [], False: []}, {True: [], False: []}
            for (x, k), r in G.items():
                if x != a:
                    continue
                hc += [q.get('head_change_norm') for q in r['rounds'] if q.get('head_change_norm') is not None]
                _, st = _stats(r)
                c = k in res[(s, a)]['collapsed']
                rr = sorted(st)
                early = [st[t] for t in rr if lo <= t <= hi]
                late = [st[t] for t in rr[-10:]]
                ln[c].append((mean([q.get('logit_norm') for q in early]), mean([q.get('logit_norm') for q in late])))
                en[c].append((mean([q.get('entropy') for q in early]), mean([q.get('entropy') for q in late])))
            moved = '-' if not hc else ('no (0)' if max(abs(x) for x in hc) == 0 else f'yes ({max(hc):.3g})')
            pair = lambda v: f'{f(mean([x[0] for x in v]), ".2f")} / {f(mean([x[1] for x in v]), ".2f")}'  # noqa: E731
            out(f'[{TAG}] E3  {a:26s} {moved:>10s}  {pair(ln[True]):>12s} | {pair(ln[False]):<12s}  '
                f'{pair(en[True]):>12s} | {pair(en[False]):<12s}')
            res[(s, a)]['head_moved'] = moved
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--settings', nargs='*', default=None)
    ap.add_argument('--window', type=int, nargs=2, default=[1, 20])
    ap.add_argument('--classes', type=int, default=3)
    ap.add_argument('--dominant', type=float, default=0.9)
    a = ap.parse_args()
    R = {key: r for key, r in load_runs(a.paths, verbose=False).items() if r['complete'] and is_paired(r)}
    print(f'[{TAG}] not pre-registered; describes existing logs only; nothing here is a result or a choice. '
          f'Runs used: complete and made with the 0007c flags ({len(R)}).')
    explore(R, a.settings, a.window[0], a.window[1], a.classes, a.dominant)


if __name__ == '__main__':
    main()
