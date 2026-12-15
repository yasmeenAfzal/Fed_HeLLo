"""V4 (docs/VALIDATION.md): log replay. Recompute, from the logged quantities of existing runs, what the code must
have computed, and compare with the logged values (catches a log that disagrees with the computation).

  python scripts/validation/v4_replay.py log/ [--arms fedprism_s2 ...] [--settings main budget_3_6_12 k5]
  python scripts/validation/v4_replay.py --run-dir <prism run dir> [...]     # one run dir, any path (validation job)

Per layer-round of every run of the given arms (layers.jsonl, rounds.jsonl, run_manifest.json):
  K       = max(P_pred / (P_pred + R), K_min)                         (Kalman update records)
  P       = (1 - K) P_pred;  Q = max(Q_raw, 1e-3 R)
  gate    = (s2_n >= 5 and s2_t > t_0.95(s2_n - 1))                    (S2 runs; s2_t None with n >= 5: sd = 0, skipped)
  applied = 'kalman' iff the gate is open (once the filter is initialised), else 's1'
  ||applied|| = s1_factor ||A|| (closed gate; ||A|| when s1_factor is None) or ||x|| min(1, trust ||A|| / ||x||)
  lambda  = lambda*(b_hat, s2, w3, wh) with w3, wh rebuilt from the logged contributors, the schedule (rounds.jsonl
            'selected'), c_i (manifest) and pi = water_fill(previous round's logged s_j, c_i, eps), s2 = logged
            sigma2_per_tier if not None else sigma2_pooled (adaptive runs with PRISM allocation only)
Exit code 0 iff no mismatch (relative tolerance 1e-6; norms 1e-5 because x is stored in float32).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
from cp10_runs import jl, load_runs  # noqa: E402
from utils.prism import _T95, lambda_star, water_fill  # noqa: E402


def _crit(df):
    return _T95[df] if df in _T95 else float(student_t.ppf(0.95, df))


def _eq(a, b, rel):
    return a is not None and b is not None and abs(a - b) <= rel * max(1e-12, abs(a), abs(b))


def replay(run, out=print):
    man = run['man']
    p = man.get('prism', {}) or {}
    kmin, trust = float(p.get('prism_kmin', 0.2)), float(p.get('prism_trust', 2.0))
    rows = jl(Path(run['path']) / 'layers.jsonl')
    sel = {x['round']: x.get('selected') for x in run['rounds']}
    s_by = {}
    for r in rows:
        s_by.setdefault(r['round'], {})[r['layer']] = r['s_j']
    c_i, eps = man.get('c_i'), float(p.get('prism_eps', 0.05))
    uniform = p.get('weighting', 'uniform') == 'uniform'
    n_i = man.get('n_i')
    lam_ok = p.get('prism_agg') == 'adaptive' and p.get('prism_alloc') == 'prism' and c_i is not None
    counts = {k: [0, 0] for k in ('K', 'P', 'Q', 'gate', 'applied_tag', 'applied_norm', 'lambda')}
    bad = []

    def check(name, ok, r, msg=''):
        counts[name][0] += 1
        if not ok:
            counts[name][1] += 1
            if len(bad) < 20:
                bad.append(f'{name} round {r["round"]} layer {r["layer"]} {msg}')

    for r in rows:
        if not r.get('C'):
            continue
        if r.get('P_pred') is not None and r.get('K') is not None and r.get('R') is not None:
            Kr = max(r['P_pred'] / (r['P_pred'] + r['R']), kmin) if r['P_pred'] + r['R'] > 0 else 1.0
            check('K', _eq(Kr, r['K'], 1e-6), r, f'{Kr} vs {r["K"]}')
            check('P', _eq((1 - r['K']) * r['P_pred'], r['P'], 1e-6), r)
            check('Q', _eq(max(r['Q_raw'], 1e-3 * r['R']), r['Q'], 1e-6), r)
        if r.get('s2_n') is not None:
            n, t = r['s2_n'], r.get('s2_t')
            if not (n >= 5 and t is None):
                g = n >= 5 and t > _crit(n - 1)
                check('gate', bool(r['s2_gate']) == bool(g), r, f'logged {r["s2_gate"]}, recomputed {g}')
            if r.get('s2_applied') is not None and r.get('K') is not None and r.get('P_pred') is not None:
                check('applied_tag', (r['s2_applied'] == 'kalman') == bool(r['s2_gate']), r)
            tag = r.get('s2_applied')
            if tag == 's1' and r.get('A_norm') is not None:
                f = 1.0 if r.get('s1_factor') is None else r['s1_factor']
                check('applied_norm', _eq(f * r['A_norm'], r['applied_norm'], 1e-5) or
                      (f * r['A_norm'] == 0 and r['applied_norm'] == 0), r)
            elif tag == 'kalman' and r.get('x_norm'):
                v = r['x_norm'] * min(1.0, trust * r['A_norm'] / max(r['x_norm'], 1e-12))
                check('applied_norm', _eq(v, r['applied_norm'], 1e-5), r)
        if lam_ok and r.get('lambda') is not None and r['round'] in sel and sel[r['round']] is not None \
                and r.get('b_hat') is not None:
            t, j, idx = r['round'], r['layer'], r.get('contributors') or []
            if t > 0 and (t - 1) not in s_by:
                continue
            s = np.ones(len(s_by[t])) if t == 0 else np.asarray([s_by[t - 1][k] for k in sorted(s_by[t - 1])])
            clients = [sel[t][i] for i in idx]
            pis = np.asarray([water_fill(s, float(c_i[i]), eps)[j] for i in clients])
            om = np.ones(len(clients)) if uniform else np.asarray([n_i[i] for i in clients], dtype=np.float64)
            w3 = om / om.sum()
            wh = (om / pis) / np.sum(om / pis)
            s2 = r['sigma2_per_tier'] if r.get('sigma2_per_tier') is not None else r.get('sigma2_pooled')
            if s2 is None:
                continue
            lr = lambda_star(r['b_hat'], s2, w3, wh)
            check('lambda', abs(lr - r['lambda']) <= 1e-6, r, f'{lr} vs {r["lambda"]}')
    return counts, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='*')
    ap.add_argument('--arms', nargs='+', default=['fedprism_s2'])
    ap.add_argument('--settings', nargs='+', default=None)
    ap.add_argument('--run-dir', nargs='+', default=None, help='replay these run dirs directly (no arm/setting filter)')
    a = ap.parse_args()
    if a.run_dir:
        runs = {}
        for d in a.run_dir:
            man = json.loads((Path(d) / 'run_manifest.json').read_text())
            runs[('dir', Path(d).name, len(runs))] = {'man': man, 'path': Path(d), 'rounds': jl(Path(d) / 'rounds.jsonl')}
        a.arms = [Path(d).name for d in a.run_dir]
    else:
        runs = load_runs(a.paths, verbose=False)
    total_bad, n_runs = 0, 0
    for (s, arm, k), r in sorted(runs.items()):
        if arm not in a.arms or (a.settings and s not in a.settings):
            continue
        n_runs += 1
        counts, bad = replay(r)
        nb = sum(v[1] for v in counts.values())
        total_bad += nb
        print(f'{s:16s} {arm:14s} seed {k}: ' + ', '.join(f'{c} {v[0] - v[1]}/{v[0]}' for c, v in counts.items())
              + (' -> PASS' if nb == 0 else ' -> FAIL'))
        for b in bad:
            print('   ', b)
    print(f'V4: {n_runs} runs, {total_bad} mismatches -> {"PASS" if n_runs and total_bad == 0 else "FAIL"}')
    sys.exit(0 if n_runs and total_bad == 0 else 1)


if __name__ == '__main__':
    main()
