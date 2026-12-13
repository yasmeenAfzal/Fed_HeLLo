"""CP-10d weak-spot diagnosis (diagnosis only, docs/PRISM.md "Budget weak spot"): where and how FedPRISM (S2)
falls behind in one (setting, seed) group, compared with the arms of the SAME group (same clients, same device
model; for packed jobs, the same GPU at the same time).

Usage:
  python scripts/analysis/diagnose_budget.py log/ --setting budget_3_6_12 --seeds 3 4 [--reference-setting main]
  python scripts/analysis/diagnose_budget.py log/ --setting k5 --seeds 1 --arm fedprism_nokalman --weights
      (CP-10d 0013: any arm; "others" = every other arm of the same group; --weights adds D6)

Reads eval.jsonl, rounds.jsonl and layers.jsonl only. Nothing here is a result or a choice; it prints what the logs
contain for the pre-registered diagnosis questions D1-D5 (docs/PRISM.md):
  D1 gate flapping       per layer, how often the S2 gate switches open <-> closed; ||applied|| / ||A|| on the
                         rounds right after a switch vs other rounds
  D2 S1 over-shrinkage   S1 factor on closed-gate layer-rounds; fraction with factor 0 (update discarded)
  D3 few contributors    layer-rounds with C < 2 (no same-round variance: S1 applies A unchanged, the gate has
                         few cosines)
  D4 instability         train loss, val accuracy, distinct predicted classes, logit norm, ||applied|| / ||A||
                         around the round where S2 falls behind
  D5 group effect        whether the other arms of the same group also drop in the same rounds
  D6 blend weights       (--weights) per layer-round: contributors C, lambda* (and its relative guard), Kish ESS of
                         the final / Hajek / Eq. 3 weights and the largest final weight, sigma fallback, zero-delta
                         contributors, ||A|| / the layer's median ||A||; before / in / after the window, the worst
                         layers in the window, and the same numbers for the reference seeds of the same arm.
                         Runs from CP-10d 0013 log the weights; for earlier PRISM-allocation runs they are
                         recomputed from the logs (pi_ij = water_fill(previous round's s_j, c_i, eps), contributors,
                         uniform or sample weights, logged lambda), and each line says which source was used.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import FEDPRISM, jl, load_runs  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OTHERS = ['fedprism_nokalman', 'fedhello', 'fedprism_kalman_v1']
GAP = 0.05        # "falls behind": S2 val more than 5 points below the best other arm of the group ...
PERSIST = 5       # ... for at least 5 consecutive evaluated rounds (descriptive threshold, not a test)


def series(ev, key, sub=None):
    out = {}
    for e in ev:
        v = e.get(key)
        if sub is not None:
            v = (v or {}).get(sub)
        if v is not None:
            out[e['round']] = v
    return out


def first_behind(s2, others):
    rounds = sorted(r for r in s2 if all(r in o for o in others))
    run = 0
    for i, r in enumerate(rounds):
        best = max(o[r] for o in others)
        run = run + 1 if s2[r] < best - GAP else 0
        if run >= PERSIST:
            return rounds[i - PERSIST + 1]
    return None


def mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def f(x, fmt='.3f'):
    return '    -' if x is None else format(x, fmt)


def layer_stats(rows, lo, hi):
    """Per-window S2 internals from layers.jsonl rows with lo <= round < hi."""
    w = [r for r in rows if lo <= r['round'] < hi and r.get('C', 0) >= 1]
    ratio = [r['applied_norm'] / r['A_norm'] for r in w
             if r.get('applied_norm') is not None and r.get('A_norm')]
    closed = [r for r in w if r.get('s2_gate') is False]
    s1 = [r['s1_factor'] for r in closed if r.get('s1_factor') is not None]
    return {'gate_open': mean([bool(r['s2_gate']) for r in w if r.get('s2_gate') is not None]),
            'K': mean([r.get('K') for r in w]), 'ratio': mean(ratio),
            'ratio_max': max(ratio) if ratio else None,
            's1_closed': mean(s1), 's1_zero': mean([x == 0 for x in s1]) if s1 else None,
            'C_lt2': mean([r['C'] < 2 for r in w]), 'clip': mean([bool(r.get('clip')) for r in w])}


def flapping(rows):
    """D1: switches per layer and ||applied||/||A|| on the round after a switch vs the rest."""
    by_layer = {}
    for r in rows:
        if r.get('s2_gate') is not None:
            by_layer.setdefault(r['layer'], []).append(r)
    switches, after, other = 0, [], []
    for j, rr in by_layer.items():
        rr.sort(key=lambda r: r['round'])
        for a, b in zip(rr, rr[1:]):
            ratio = b['applied_norm'] / b['A_norm'] if b.get('A_norm') and b.get('applied_norm') is not None else None
            if a['s2_gate'] != b['s2_gate']:
                switches += 1
                after.append(ratio)
            else:
                other.append(ratio)
    n_layers = max(len(by_layer), 1)
    return switches / n_layers, mean(after), mean(other)


def kish(w):
    w = np.asarray(w, dtype=np.float64)
    q = float(np.sum(w * w))
    return float(np.sum(w)) ** 2 / q if q > 0 else None


def weight_rows(run, rows=None):
    """D6: per layer-round blend-weight statistics. Logged fields (CP-10d 0013 on) are used as they are; for earlier
    PRISM-allocation runs they are recomputed from the logs. Returns (rows with 'ess_f', 'ess_h', 'ess_3', 'w_max',
    'A_rel' filled where possible, source)."""
    rows = rows if rows is not None else jl(Path(run['path']) / 'layers.jsonl')
    man = run['man']
    p = man.get('prism', {}) or {}
    src = 'logged'
    if not any(r.get('ess_f') is not None for r in rows):
        src = 'not available'
        if p.get('prism_agg') == 'eq3':             # Eq. 3 needs no pi: w = omega / sum omega over contributors
            src = 'recomputed (eq3)'
            sel = {x['round']: x['selected'] for x in run['rounds']}
            n_i, uniform = man.get('n_i'), p.get('weighting', 'uniform') == 'uniform'
            for r in rows:
                idx = r.get('contributors') or []
                if not idx or r['round'] not in sel or (not uniform and n_i is None):
                    continue
                cl = [sel[r['round']][i] for i in idx]
                om = np.ones(len(cl)) if uniform else np.asarray([n_i[i] for i in cl], dtype=np.float64)
                w3 = om / om.sum()
                r.update(ess_f=kish(w3), ess_3=kish(w3), w_max=float(np.max(w3)))
        elif p.get('prism_alloc', 'prism') == 'prism' and man.get('c_i') is not None:
            from utils.prism import water_fill
            src = 'recomputed'
            sel = {x['round']: x['selected'] for x in run['rounds']}
            s_by = {}
            for r in rows:
                s_by.setdefault(r['round'], {})[r['layer']] = r['s_j']
            eps, c_i, n_i = float(p.get('prism_eps', 0.05)), man['c_i'], man.get('n_i')
            uniform = p.get('weighting', 'uniform') == 'uniform'
            cache = {}
            for r in rows:
                t, j, idx = r['round'], r['layer'], r.get('contributors') or []
                if not idx or t not in sel:
                    continue
                if t == 0:
                    s_prev = None
                elif (t - 1) in s_by:
                    s_prev = tuple(s_by[t - 1][k] for k in sorted(s_by[t - 1]))
                else:
                    continue
                clients = [sel[t][i] for i in idx]
                pis = []
                for i in clients:
                    key = (s_prev, c_i[i])
                    if key not in cache:
                        s = np.ones(len(s_by[t])) if s_prev is None else np.asarray(s_prev)
                        cache[key] = water_fill(s, float(c_i[i]), eps)
                    pis.append(cache[key][j])
                om = np.ones(len(clients)) if uniform else np.asarray([n_i[i] for i in clients], dtype=np.float64)
                w3 = om / om.sum()
                wh = (om / np.asarray(pis)) / np.sum(om / np.asarray(pis))
                lam = r.get('lambda')
                lam = 0.0 if lam is None or lam != lam else lam
                wf = (1 - lam) * w3 + lam * wh
                r.update(ess_f=kish(wf), ess_h=kish(wh), ess_3=kish(w3), w_max=float(np.max(wf)))
    med = {}
    for r in rows:
        if r.get('A_norm'):
            med.setdefault(r['layer'], []).append(r['A_norm'])
    med = {j: float(np.median(v)) for j, v in med.items()}
    for r in rows:
        if r.get('A_norm') and med.get(r['layer']):
            r['A_rel'] = r['A_norm'] / med[r['layer']]
    return rows, src


def weight_stats(rows, lo, hi):
    w = [r for r in rows if lo <= r['round'] < hi and r.get('C', 0) >= 1]
    lam = [r.get('lambda') for r in w if r.get('lambda') is not None and r.get('lambda') == r.get('lambda')]
    ess = [r['ess_f'] for r in w if r.get('ess_f') is not None]
    arel = [r['A_rel'] for r in w if r.get('A_rel') is not None]
    big = sorted(arel)[int(0.9 * len(arel))] if len(arel) >= 10 else None
    ess_big = [r['ess_f'] for r in w if r.get('ess_f') is not None and big is not None and r.get('A_rel', 0) >= big]
    ess_rest = [r['ess_f'] for r in w if r.get('ess_f') is not None and big is not None and r.get('A_rel', 0) < big]
    return {'n': len(w), 'C': mean([r['C'] for r in w]), 'C_le2': mean([r['C'] <= 2 for r in w]),
            'lam': mean(lam), 'lam0': mean([x == 0 for x in lam]) if lam else None,
            'lam1': mean([x == 1 for x in lam]) if lam else None,
            'lam_guard': mean([bool(r['lam_guard']) for r in w if r.get('lam_guard') is not None]),
            'ess_f': mean(ess), 'ess_lt2': mean([x < 2 for x in ess]) if ess else None,
            'lowess_c2': mean([r['C'] >= 2 for r in w if r.get('ess_f') is not None and r['ess_f'] < 2]),
            'ess_h': mean([r.get('ess_h') for r in w]), 'w_max': mean([r.get('w_max') for r in w]),
            'w_max_max': max([r['w_max'] for r in w if r.get('w_max') is not None], default=None),
            'A_rel_max': max(arel) if arel else None,
            'ess_top10_A': float(np.median(ess_big)) if ess_big else None,
            'ess_rest': float(np.median(ess_rest)) if ess_rest else None,
            'sig_fb': mean([bool(r.get('sigma_fallback')) for r in w if r['C'] >= 2]),
            'zero_delta': mean([r.get('zero_delta_contributors', 0) > 0 for r in w])}


W_HDR = (f'  {"":12s} {"n":>5s} {"C":>5s} {"C<=2":>5s} {"lam":>5s} {"lam=0":>5s} {"lam=1":>5s} {"guard":>5s} '
         f'{"ESS":>5s} {"ESS<2":>5s} {"ESSh":>5s} {"wmax":>5s} {"wmax*":>5s} {"A/med*":>6s} {"ESS|topA":>8s} '
         f'{"ESS|rest":>8s} {"sigfb":>5s} {"0-dlt":>5s} {"C>=2|ESS<2":>10s}')


def w_line(name, st):
    g = lambda k, fm='.2f': f(st[k], fm)  # noqa: E731
    return (f'  {name:12s} {st["n"]:5d} {g("C", ".1f"):>5s} {g("C_le2"):>5s} {g("lam"):>5s} {g("lam0"):>5s} '
            f'{g("lam1"):>5s} {g("lam_guard"):>5s} {g("ess_f"):>5s} {g("ess_lt2"):>5s} {g("ess_h"):>5s} '
            f'{g("w_max"):>5s} {g("w_max_max"):>5s} {g("A_rel_max", ".1f"):>6s} {g("ess_top10_A"):>8s} '
            f'{g("ess_rest"):>8s} {g("sig_fb"):>5s} {g("zero_delta"):>5s} {g("lowess_c2"):>10s}')


def describe_weights(R, setting, seed, arm, t0, lo, hi, ref_seeds, out=print):
    run = R[(setting, arm, seed)]
    rows, src = weight_rows(run)
    n = len(run['rounds'])
    out(f'  -- D6 blend weights of {arm} (weights: {src}); columns: layer-rounds, mean C, frac C<=2, mean lambda*, '
        'frac lambda=0 / =1, frac lambda guard, mean Kish ESS of the final weights, frac ESS<2, mean ESS of the Hajek '
        'weights, mean / max largest weight, max ||A||/layer median, median ESS on the top-10% ||A|| layer-rounds vs '
        'the rest, frac sigma fallback (C>=2), frac with a zero-delta contributor, frac C>=2 among ESS<2 layer-rounds')
    out(W_HDR)
    for name, (a, b) in (('before', (0, lo)), ('window', (lo, hi)), ('after', (hi, n)), ('first 20', (0, 20))):
        if b > a:
            out(w_line(name, weight_stats(rows, a, b)))
    for k in ref_seeds:
        if k != seed and (setting, arm, k) in R:
            rr, s2 = weight_rows(R[(setting, arm, k)])
            out(w_line(f'ref s{k} w', weight_stats(rr, lo, hi)) + f'   (same rounds, seed {k}, weights: {s2})')
            out(w_line(f'ref s{k} 0-20', weight_stats(rr, 0, 20)))
    rounds_t = {x['round']: x for x in run['rounds']}
    zc = [rounds_t[t].get('layers_zero_contrib') for t in range(lo, hi) if t in rounds_t]
    out(f'  layers with no contributor per round in the window: mean {f(mean(zc), ".2f")}, max {max([z for z in zc if z is not None], default=None)}')
    out('  -- D6 per layer in the window: mean C, frac C<=2, mean lambda*, min ESS, max weight, max ||A||/median')
    for j in sorted({r['layer'] for r in rows}):
        w = [r for r in rows if r['layer'] == j and lo <= r['round'] < hi and r.get('C', 0) >= 1]
        if not w:
            out(f'  layer {j:2d}: no contributor in the window')
            continue
        out(f'  layer {j:2d}: C {f(mean([r["C"] for r in w]), ".1f")}  C<=2 {f(mean([r["C"] <= 2 for r in w]), ".2f")}  '
            f'lambda {f(mean([r.get("lambda") for r in w]), ".2f")}  '
            f'min ESS {f(min([r["ess_f"] for r in w if r.get("ess_f") is not None], default=None), ".2f")}  '
            f'max w {f(max([r["w_max"] for r in w if r.get("w_max") is not None], default=None), ".2f")}  '
            f'max A/med {f(max([r["A_rel"] for r in w if r.get("A_rel") is not None], default=None), ".1f")}')


def describe_group(R, setting, seed, ref_rows=None, out=print, arm=None, weights=False, ref_seeds=()):
    arm = arm or FEDPRISM
    s2 = R.get((setting, arm, seed))
    if s2 is None:
        out(f'!! no {arm} run for {setting} seed {seed}')
        return
    if arm == FEDPRISM:
        others = {a: R[(setting, a, seed)] for a in OTHERS if (setting, a, seed) in R}
    else:
        others = {a: r for (s, a, k), r in sorted(R.items()) if s == setting and k == seed and a != arm}
    out(f'\n################ {setting} seed {seed}: {arm} on {s2["model"]} (job {s2["job"]}, node {s2["node"]}); '
        f'others: ' + ', '.join(f'{a} ({r["model"]}, job {r["job"]})' for a, r in others.items()))
    if any(r['model'] != s2['model'] for r in others.values()):
        out('!! device models differ inside the group: the comparison below is not paired')
    val = {a: series(r['ev'], 'val_acc') for a, r in [(arm, s2)] + list(others.items())}
    t0 = first_behind(val[arm], [val[a] for a in others]) if others else None
    out(f'  falls behind (val > {GAP:.2f} below the best other arm for >= {PERSIST} rounds) from round: '
        f'{t0 if t0 is not None else "never"}')
    out('  -- val accuracy every 10 rounds (and the last round)')
    rounds = sorted(val[arm])
    pick = [r for r in rounds if r % 10 == 0] + ([rounds[-1]] if rounds and rounds[-1] % 10 else [])
    out('  round  ' + ' '.join(f'{a[:16]:>16s}' for a in val))
    for r in pick:
        out(f'  {r:5d}  ' + ' '.join(f'{f(val[a].get(r)):>16s}' for a in val))
    # D4 / D5 around t0
    lo, hi = (max(0, t0 - 10), t0 + 10) if t0 is not None else (0, len(s2['rounds']))
    out(f'  -- D4/D5 window rounds {lo}-{hi - 1}: train loss, val, distinct predicted classes, logit norm')
    for a, r in [(arm, s2)] + list(others.items()):
        tl = {x['round']: x.get('train_loss') for x in r['rounds']}
        ncls, ln = series(r['ev'], 'val_stats', 'n_classes_pred'), series(r['ev'], 'val_stats', 'logit_norm')
        w = range(lo, hi)
        out(f'  {a:26s} train_loss {f(mean([tl.get(t) for t in w]))}  val {f(mean([val[a].get(t) for t in w]))}  '
            f'min classes {min([ncls[t] for t in w if t in ncls], default=None)}  '
            f'max logit_norm {f(max([ln[t] for t in w if t in ln], default=None), ".1f")}')
    rows = jl(Path(s2['path']) / 'layers.jsonl')
    out('  -- S2 internals (layers.jsonl): before / in the window / after')
    out(f'  {"":12s} {"gate_open":>9s} {"K":>6s} {"app/A":>6s} {"max":>6s} {"s1(closed)":>10s} {"s1=0":>6s} '
        f'{"C<2":>6s} {"clip":>6s}')
    n = len(s2['rounds'])
    for name, (a, b) in (('before', (0, lo)), ('window', (lo, hi)), ('after', (hi, n))):
        if b > a:
            st = layer_stats(rows, a, b)
            out(f'  {name:12s} {f(st["gate_open"]):>9s} {f(st["K"]):>6s} {f(st["ratio"]):>6s} {f(st["ratio_max"]):>6s} '
                f'{f(st["s1_closed"]):>10s} {f(st["s1_zero"]):>6s} {f(st["C_lt2"]):>6s} {f(st["clip"]):>6s}')
    if ref_rows is not None:
        st = layer_stats(ref_rows, 0, 10 ** 9)
        out(f'  {"reference":12s} {f(st["gate_open"]):>9s} {f(st["K"]):>6s} {f(st["ratio"]):>6s} '
            f'{f(st["ratio_max"]):>6s} {f(st["s1_closed"]):>10s} {f(st["s1_zero"]):>6s} {f(st["C_lt2"]):>6s} '
            f'{f(st["clip"]):>6s}   (reference setting, all rounds)')
    if weights:
        describe_weights(R, setting, seed, arm, t0, lo, hi, ref_seeds, out)
    if not any(r.get('s2_gate') is not None for r in rows):
        return
    sw, after, other = flapping(rows)
    out(f'  -- D1 gate switches per layer over the run: {sw:.1f}; app/A on the round after a switch {f(after)} vs '
        f'other rounds {f(other)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--setting', default='budget_3_6_12')
    ap.add_argument('--seeds', type=int, nargs='+', default=[3, 4])
    ap.add_argument('--reference-setting', default='main')
    ap.add_argument('--arm', default=FEDPRISM, help='arm to diagnose (default: FedPRISM)')
    ap.add_argument('--weights', action='store_true', help='add D6 (blend weights, ESS, guards)')
    ap.add_argument('--reference-seeds', type=int, nargs='*', default=[0, 1, 2, 3, 4],
                    help='other seeds of the same arm and setting printed as reference in D6')
    a = ap.parse_args()
    R = load_runs(a.paths, verbose=False)
    ref = [jl(Path(r['path']) / 'layers.jsonl') for (s, arm, _), r in R.items()
           if s == a.reference_setting and arm == a.arm]
    ref_rows = [x for rr in ref for x in rr] if ref else None
    for k in a.seeds:
        describe_group(R, a.setting, k, ref_rows, arm=a.arm, weights=a.weights, ref_seeds=a.reference_seeds)


if __name__ == '__main__':
    main()
