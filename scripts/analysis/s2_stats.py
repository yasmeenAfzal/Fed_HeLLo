"""CP-10d 0010: statistics of the S2 gate, the Kalman gain and the S1 shrinkage factor, from layers.jsonl.

Usage: python scripts/analysis/s2_stats.py log/ [--settings main budget_3_6_12]

Per (setting, arm, seed) and pooled per (setting, arm), split into rounds 1-20 (index 0-19) and rounds 21+:
  gate_open   fraction of layer-rounds with the S2 gate open (s2_gate true), over layer-rounds with a gate value
  kalman_app  fraction of layer-rounds where the Kalman output was applied (s2_applied == 'kalman')
  K           mean / median / 10th and 90th percentile of the Kalman gain where the filter ran
  s1_factor   mean / median of the S1 factor max(0, 1 - v / ||A||^2) (logged by S1 and S2)
Numbers are read from the logs only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cp10_runs import jl, load_runs  # noqa: E402

ARMS = ('fedprism_s2', 'fedprism_s2b', 'fedprism_s1', 'fedprism_kalman_v1')


def stats(rows):
    def f(key, pred):
        v = [r.get(key) for r in rows if r.get(key) is not None]
        return float(np.mean([pred(x) for x in v])) if v else None

    K = np.array([r['K'] for r in rows if r.get('K') is not None], dtype=float)
    s1 = np.array([r['s1_factor'] for r in rows if r.get('s1_factor') is not None], dtype=float)
    return {'n': len(rows), 'gate_open': f('s2_gate', bool), 'kalman_app': f('s2_applied', lambda x: x == 'kalman'),
            'K_mean': float(K.mean()) if K.size else None, 'K_med': float(np.median(K)) if K.size else None,
            'K_p10': float(np.percentile(K, 10)) if K.size else None,
            'K_p90': float(np.percentile(K, 90)) if K.size else None,
            's1_mean': float(s1.mean()) if s1.size else None, 's1_med': float(np.median(s1)) if s1.size else None}


COLS = ('n', 'gate_open', 'kalman_app', 'K_mean', 'K_med', 'K_p10', 'K_p90', 's1_mean', 's1_med')


def fmt(v):
    return '      -' if v is None else f'{v:7d}' if isinstance(v, int) else f'{v:7.3f}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--settings', nargs='*', default=['main', 'budget_3_6_12'])
    a = ap.parse_args()
    runs = load_runs(a.paths, verbose=False)
    print(f'{"setting":14s} {"arm":20s} {"seed":>4s} {"rounds":7s} ' + ' '.join(f'{c:>7s}' for c in COLS))
    for s in a.settings:
        for arm in ARMS:
            pooled = {'r1-20': [], 'r21+': []}
            for (ss, aa, k), r in sorted(runs.items()):
                if (ss, aa) != (s, arm):
                    continue
                rows = [x for x in jl(Path(r['path']) / 'layers.jsonl') if x.get('C', 0) >= 1]
                parts = {'r1-20': [x for x in rows if x['round'] < 20], 'r21+': [x for x in rows if x['round'] >= 20]}
                for name, rr in parts.items():
                    pooled[name].extend(rr)
                    st = stats(rr)
                    print(f'{s:14s} {arm:20s} {k:4d} {name:7s} ' + ' '.join(fmt(st[c]) for c in COLS))
            for name, rr in pooled.items():
                if rr:
                    st = stats(rr)
                    print(f'{s:14s} {arm:20s} {"all":>4s} {name:7s} ' + ' '.join(fmt(st[c]) for c in COLS))


if __name__ == '__main__':
    main()
