"""CP-10c diagnosis of the Kalman failure at budgets 3/6/12, from logs only (no GPU, nothing is re-run).

Usage:
  python scripts/analysis/diagnose_kalman.py <path> [<path> ...] [--target SETTING] [--reference SETTING] [--seed K]
    <path>       run dirs, log/cp10_* result dirs, setting dirs, the experiments root or log/ (cp10_runs.py)
    --target     setting that failed       (default budget_3_6_12; diagnostic runs: diag_budget_3_6_12)
    --reference  setting that worked       (default main;          diagnostic runs: diag_main)
    --seed       seed to compare           (default 0)
  e.g. python scripts/analysis/diagnose_kalman.py log/ --target diag_budget_3_6_12 --reference diag_main

Finds fedprism and fedprism_nokalman for each setting (same discovery rules as compare_cp10.py) and reports,
from layers.jsonl / rounds.jsonl / eval.jsonl: the test/val curve; contributors C per layer-round (0, 1, >=2)
and the longest gap between trained rounds; K (and how often it sits at K_min); R, P, Q; ||A|| against the
applied update; the trust-region clip fraction; lambda; s_j and mean pi per layer. It then tests four
hypotheses with thresholds fixed in this file BEFORE looking at the data (they are not tuned):

  H1 over-smoothing: K at K_min in >= 50% of filtered layer-rounds in the target setting and at least twice the
     reference setting's rate, with R / P_pred (= (1-K)/K off the floor) median >= 4.
  H2 stale x: some layer has C = 0 in >= 50% of rounds or a gap of >= 10 rounds without contributors, and the
     target setting's C = 0 fraction is at least twice the reference's.
  H3 clipping: clip fraction >= 10% of filtered layer-rounds and at least twice the reference's.
  H4 Q collapse: Q at its floor (Q <= 1.001e-3 R) in >= 50% of filtered layer-rounds and at least twice the
     reference's.
  H5 step shrinkage (CP-10c): the median ||applied|| / ||A|| is <= 0.7 and at least 0.1 below the reference's,
     i.e. the filter averages weakly aligned updates and shortens the step. Tested per LoRA factor (A, B), over
     rounds 1-20 and over the later rounds. Needs the per-factor logs of runs made after patch 0006.
  H6 changing directions (CP-10c): the median cos(A_t, A_t-1) of the measured layer update is at least 0.1 lower
     in the target setting than in the reference, in either factor (smoothing then averages directions that
     cancel). Needs the same logs.
Usage for the diagnostic runs: --target diag_budget_3_6_12 --reference diag_main.

Every number is read from the logs. ||applied|| and the innovation norm are logged only by runs made after
CP-10c; for older runs the script says the field is missing rather than estimating it.
"""
import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import jl, load_runs  # noqa: E402

KMIN_DEFAULT = 0.2


def find(paths, seed, settings):
    runs = {}
    for (setting, arm, k), r in load_runs(paths).items():
        if k == seed and setting in settings and arm in ('fedprism_kalman_v1', 'fedprism_nokalman'):
            r['layers'] = jl(r['path'] / 'layers.jsonl')
            runs[(setting, arm)] = r
    return runs


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def frac(xs):
    xs = list(xs)
    return sum(1 for x in xs if x) / len(xs) if xs else None


def f(v, w=3):
    return '-' if v is None else (f'{v:.{w}f}' if isinstance(v, float) else str(v))


def summarise(r, kmin):
    L = r['layers']
    by_layer = defaultdict(list)
    for x in L:
        by_layer[x['layer']].append(x)
    n_rounds = len(r['rounds'])
    C = [x.get('C', 0) for x in L]
    filt = [x for x in L if x.get('K') is not None and x.get('C', 0) >= 1]
    s = dict(n_rounds=n_rounds, n_layer_rounds=len(L))
    s['C0'], s['C1'], s['C2'] = frac(c == 0 for c in C), frac(c == 1 for c in C), frac(c >= 2 for c in C)
    s['K_mean'] = statistics.mean(x['K'] for x in filt) if filt else None
    s['K_at_min'] = frac(x['K'] <= kmin + 1e-9 for x in filt)
    s['K_at_min_C1'] = frac(x['K'] <= kmin + 1e-9 for x in filt if x['C'] == 1)
    s['K_at_min_C2'] = frac(x['K'] <= kmin + 1e-9 for x in filt if x['C'] >= 2)
    off = [x for x in filt if x['K'] > kmin + 1e-9 and x['K'] < 1.0]
    s['R_over_Ppred'] = med((1 - x['K']) / x['K'] for x in off)
    s['R_med'], s['P_med'], s['Q_med'] = (med(x.get(k) for x in filt) for k in ('R', 'P', 'Q'))
    qf = [x for x in filt if x.get('Q') is not None and x.get('R')]
    s['Q_at_floor'] = frac(x['Q'] <= 1.001e-3 * x['R'] for x in qf)
    s['Q_raw_neg'] = frac(x['Q_raw'] < 0 for x in filt if x.get('Q_raw') is not None)
    s['clip'] = frac(bool(x.get('clip')) for x in filt)
    s['lambda_mean'] = med(x.get('lambda') for x in L if x.get('C', 0) >= 1 and x.get('lambda') == x.get('lambda'))
    have_applied = any(x.get('applied_norm') is not None for x in L)
    s['applied_over_A'] = med(x['applied_norm'] / x['A_norm'] for x in L
                              if x.get('applied_norm') is not None and x.get('A_norm')) if have_applied else 'not logged'
    s['innov_over_A'] = med(x['innov_norm'] / x['A_norm'] for x in L
                            if x.get('innov_norm') is not None and x.get('A_norm')) if have_applied else 'not logged'
    per = {}
    for j, xs in sorted(by_layer.items()):
        gaps, cur = [], 0
        for x in xs:
            cur = cur + 1 if x.get('C', 0) == 0 else 0
            gaps.append(cur)
        ks = [x['K'] for x in xs if x.get('K') is not None and x.get('C', 0) >= 1]
        per[j] = dict(C0=frac(x.get('C', 0) == 0 for x in xs), C_mean=statistics.mean(x.get('C', 0) for x in xs),
                      max_gap=max(gaps) if gaps else 0, K_mean=statistics.mean(ks) if ks else None,
                      s_last=xs[-1].get('s_j'), pi_mean=statistics.mean(x['mean_pi'] for x in xs
                                                                       if x.get('mean_pi') is not None)
                      if any(x.get('mean_pi') is not None for x in xs) else None)
    s['per_layer'] = per
    fac = {}
    for g in ('lora_A', 'lora_B'):
        for span, keep in (('r1-20', lambda t: t < 20), ('r21+', lambda t: t >= 20)):
            xs = [x['factors'][g] for x in L if keep(x['round']) and x.get('factors') and g in x['factors']]
            fac[(g, span)] = {m: med(v.get(m) for v in xs) for m in
                              ('applied_over_A', 'x_over_z', 'cos_A_prev', 'cos_applied_A')} if xs else None
    s['factors'] = fac
    hc = [x.get('head_change_norm') for x in r['rounds'] if 'head_change_norm' in x]
    s['head_change_max'] = max(hc) if hc else 'not logged'
    s['max_layer_C0'] = max(p['C0'] for p in per.values()) if per else None
    s['max_gap'] = max(p['max_gap'] for p in per.values()) if per else None
    return s


def verdict(name, ok, why):
    state = 'CANNOT TEST' if ok is None else ('SUPPORTED' if ok else 'NOT SUPPORTED')
    print(f'  {name}: {state}  ({why})')


def ratio_ok(a, b, lo):
    if a is None or b is None:
        return None
    return a >= lo and a >= 2 * b


def main():
    ap = argparse.ArgumentParser(usage=__doc__.split('Finds')[0])
    ap.add_argument('roots', nargs='+')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--target', default='budget_3_6_12')
    ap.add_argument('--reference', default='main')
    ap.add_argument('--kmin', type=float, default=KMIN_DEFAULT)
    a = ap.parse_args()
    runs = find(a.roots, a.seed, {a.target, a.reference})
    need = [(s, arm) for s in (a.target, a.reference) for arm in ('fedprism_kalman_v1', 'fedprism_nokalman')]
    for k in need:
        print(f'{"found " if k in runs else "MISSING"} {k[0]:14s} {k[1]:18s} '
              f'{runs[k]["path"] if k in runs else ""}')
    if (a.target, 'fedprism_kalman_v1') not in runs:
        sys.exit('need at least the target-setting fedprism run')

    print('\n== test / val accuracy: every round 1-20, then every 10')
    for k, r in sorted(runs.items()):
        ev = r['ev']
        pts = sorted(set(list(range(min(20, len(ev)))) + list(range(29, len(ev), 10)) + [len(ev) - 1]))
        print(f'  {k[0]:14s} {k[1]:18s} ' + ' '.join(
            f'r{t + 1}:{ev[t]["test_acc"]:.3f}/{f(ev[t].get("val_acc"))}' for t in pts))

    S = {k: summarise(r, a.kmin) for k, r in runs.items()}
    rows = ['n_rounds', 'C0', 'C1', 'C2', 'max_layer_C0', 'max_gap', 'K_mean', 'K_at_min', 'K_at_min_C1',
            'K_at_min_C2', 'R_over_Ppred', 'R_med', 'P_med', 'Q_med', 'Q_at_floor', 'Q_raw_neg', 'clip',
            'lambda_mean', 'applied_over_A', 'innov_over_A']
    keys = sorted(S)
    print('\n== summary over layer-rounds (K, R, P, Q, clip: rounds where the filter ran with C >= 1)')
    print('  ' + f'{"":16s}' + ''.join(f'{k[0][:9] + "/" + k[1].replace("fedprism", "fp")[:10]:>22s}' for k in keys))
    for row in rows:
        print('  ' + f'{row:16s}' + ''.join(f'{f(S[k][row], 4) if not isinstance(S[k][row], str) else S[k][row]:>22s}'
                                            for k in keys))

    print('\n== per LoRA factor (medians over layer-rounds; A = measured update z, x = filter state)')
    for k in keys:
        if not any(S[k]['factors'].values()):
            print(f'  {k[0]} / {k[1]}: per-factor fields not logged (run made before patch 0006)')
            continue
        for (g, span), v in S[k]['factors'].items():
            if v:
                print(f'  {k[0]:14s} {k[1]:18s} {g:6s} {span:6s} ' + '  '.join(f'{m} {f(x)}' for m, x in v.items()))
    print('  classifier head: never uploaded and never filtered (plain FedAvg path receives no uploads); '
          'max server-side change per round: ' + ', '.join(f'{k[1]} {f(S[k]["head_change_max"], 6) if not isinstance(S[k]["head_change_max"], str) else S[k]["head_change_max"]}' for k in keys))

    for k in keys:
        print(f'\n== per layer: {k[0]} / {k[1]}')
        print('  layer  C=0 frac  mean C  max gap  mean K   s_j(last)  mean pi')
        for j, p in S[k]['per_layer'].items():
            print(f'  {j:5d}  {f(p["C0"]):>8s}  {f(p["C_mean"], 2):>6s}  {p["max_gap"]:7d}  {f(p["K_mean"]):>6s}  '
                  f'{f(p["s_last"], 4):>9s}  {f(p["pi_mean"]):>7s}')

    T, Rf = S.get((a.target, 'fedprism_kalman_v1')), S.get((a.reference, 'fedprism_kalman_v1'))
    print(f'\n== hypotheses ({a.target} vs {a.reference}, fedprism, seed {a.seed}; thresholds fixed in the file header)')
    if Rf is None:
        print('  reference run missing: the comparisons below cannot be made')
        Rf = {}
    h1 = ratio_ok(T['K_at_min'], Rf.get('K_at_min'), 0.5)
    if h1 is not None:
        h1 = h1 and (T['R_over_Ppred'] is None or T['R_over_Ppred'] >= 4)
    verdict('H1 over-smoothing (K at K_min, R >> P)', h1,
            f'K at K_min {f(T["K_at_min"])} vs {f(Rf.get("K_at_min"))}; median R/P_pred off the floor '
            f'{f(T["R_over_Ppred"], 2)}')
    h2 = None
    if Rf.get('C0') is not None:
        h2 = (T['max_layer_C0'] >= 0.5 or T['max_gap'] >= 10) and T['C0'] >= 2 * Rf['C0']
    verdict('H2 stale x on rarely trained layers', h2,
            f'worst layer C=0 frac {f(T["max_layer_C0"])}, longest gap {T["max_gap"]} rounds, C=0 overall '
            f'{f(T["C0"])} vs {f(Rf.get("C0"))}')
    verdict('H3 trust-region clipping', ratio_ok(T['clip'], Rf.get('clip'), 0.10),
            f'clip frac {f(T["clip"])} vs {f(Rf.get("clip"))}')
    verdict('H4 adaptive Q collapses to its floor', ratio_ok(T['Q_at_floor'], Rf.get('Q_at_floor'), 0.5),
            f'Q at floor {f(T["Q_at_floor"])} vs {f(Rf.get("Q_at_floor"))}; Q_raw < 0 {f(T["Q_raw_neg"])}')
    def fac(S_, g, span, m):
        v = (S_ or {}).get('factors', {}).get((g, span)) if S_ else None
        return None if not v else v.get(m)
    for g in ('lora_A', 'lora_B'):
        for span in ('r1-20', 'r21+'):
            ta, ra = fac(T, g, span, 'applied_over_A'), fac(Rf, g, span, 'applied_over_A')
            h5 = None if ta is None or ra is None else (ta <= 0.7 and ta <= ra - 0.1)
            verdict(f'H5 step shrinkage, {g}, {span}', h5, f'median ||applied||/||A|| {f(ta)} vs {f(ra)}')
    for g in ('lora_A', 'lora_B'):
        ta = [fac(T, g, sp, 'cos_A_prev') for sp in ('r1-20', 'r21+')]
        ra = [fac(Rf, g, sp, 'cos_A_prev') for sp in ('r1-20', 'r21+')]
        ok = None if None in ta + ra else any(t <= r_ - 0.1 for t, r_ in zip(ta, ra))
        verdict(f'H6 direction change, {g}', ok, f'median cos(A_t, A_t-1) r1-20/r21+ {f(ta[0])}/{f(ta[1])} vs '
                f'{f(ra[0])}/{f(ra[1])}')
    nk = S.get((a.target, 'fedprism_nokalman'))
    if nk:
        print(f'  context: {a.target} no-Kalman C=0 frac {f(nk["C0"])}, worst layer {f(nk["max_layer_C0"])}, '
              f'longest gap {nk["max_gap"]} (same allocation rule without the filter)')


if __name__ == '__main__':
    main()
