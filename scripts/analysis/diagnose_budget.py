"""CP-10d weak-spot diagnosis (diagnosis only, docs/PRISM.md "Budget weak spot"): where and how FedPRISM (S2)
falls behind in one (setting, seed) group, compared with the arms of the SAME group (same clients, same device
model; for packed jobs, the same GPU at the same time).

Usage:
  python scripts/analysis/diagnose_budget.py log/ --setting budget_3_6_12 --seeds 3 4 [--reference-setting main]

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
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import FEDPRISM, jl, load_runs  # noqa: E402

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


def describe_group(R, setting, seed, ref_rows=None, out=print):
    s2 = R.get((setting, FEDPRISM, seed))
    if s2 is None:
        out(f'!! no {FEDPRISM} run for {setting} seed {seed}')
        return
    others = {a: R[(setting, a, seed)] for a in OTHERS if (setting, a, seed) in R}
    out(f'\n################ {setting} seed {seed}: {FEDPRISM} on {s2["model"]} (job {s2["job"]}, node {s2["node"]}); '
        f'others: ' + ', '.join(f'{a} ({r["model"]}, job {r["job"]})' for a, r in others.items()))
    if any(r['model'] != s2['model'] for r in others.values()):
        out('!! device models differ inside the group: the comparison below is not paired')
    val = {a: series(r['ev'], 'val_acc') for a, r in [(FEDPRISM, s2)] + list(others.items())}
    t0 = first_behind(val[FEDPRISM], [val[a] for a in others]) if others else None
    out(f'  falls behind (val > {GAP:.2f} below the best other arm for >= {PERSIST} rounds) from round: '
        f'{t0 if t0 is not None else "never"}')
    out('  -- val accuracy every 10 rounds (and the last round)')
    rounds = sorted(val[FEDPRISM])
    pick = [r for r in rounds if r % 10 == 0] + ([rounds[-1]] if rounds and rounds[-1] % 10 else [])
    out('  round  ' + ' '.join(f'{a[:16]:>16s}' for a in val))
    for r in pick:
        out(f'  {r:5d}  ' + ' '.join(f'{f(val[a].get(r)):>16s}' for a in val))
    # D4 / D5 around t0
    lo, hi = (max(0, t0 - 10), t0 + 10) if t0 is not None else (0, len(s2['rounds']))
    out(f'  -- D4/D5 window rounds {lo}-{hi - 1}: train loss, val, distinct predicted classes, logit norm')
    for a, r in [(FEDPRISM, s2)] + list(others.items()):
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
    sw, after, other = flapping(rows)
    out(f'  -- D1 gate switches per layer over the run: {sw:.1f}; app/A on the round after a switch {f(after)} vs '
        f'other rounds {f(other)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--setting', default='budget_3_6_12')
    ap.add_argument('--seeds', type=int, nargs='+', default=[3, 4])
    ap.add_argument('--reference-setting', default='main')
    a = ap.parse_args()
    R = load_runs(a.paths, verbose=False)
    ref = [jl(Path(r['path']) / 'layers.jsonl') for (s, arm, _), r in R.items()
           if s == a.reference_setting and arm == FEDPRISM]
    ref_rows = [x for rr in ref for x in rr] if ref else None
    for k in a.seeds:
        describe_group(R, a.setting, k, ref_rows)


if __name__ == '__main__':
    main()
