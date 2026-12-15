"""V3 (docs/VALIDATION.md): compare the project's server step with the independent numpy reference
(validation/reference_server_step.py) on dumped real rounds (FEDPRISM_DUMP_DIR, written by prism_average_lora).

  python scripts/validation/v3_compare.py <dump dir> [--tol 1e-6]

For every dumped round: (a) single step: the reference starts from the dumped per-layer state and must give the same
new global LoRA tensors (max abs diff <= tol per layer), the same gate and the same new state scalars (rel. 1e-9);
(b) chained: over consecutive dumped rounds the reference carries its OWN state from the first dumped round on.
Exit code 0 iff every check passes. Only the S2 configuration (adaptive, Kalman on, stage2 s2) is covered.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'validation'))
from reference_server_step import server_step  # noqa: E402

SCALARS = ('sigma2', 'sigma2_tier', 'b', 'P', 'Q', 'Q_raw')


def _close(a, b, rel=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def compare(d, states, tol, out, label):
    new, st, _ = server_step(d['global_before'], d['uploads'], d['pi'], d['n'], d['tiers'], d['layer_keys'],
                             d['head_keys'], states, d['cfg'])
    ok, worst = True, 0.0
    for j, keys in d['layer_keys'].items():
        diff = max(float(np.max(np.abs(new[k] - d['global_after'][k]))) for k in keys)
        worst = max(worst, diff)
        sa = d['states_after'][j]
        bad = [s for s in SCALARS if not _close(st[j][s], sa[s])]
        if st[j]['init'] != sa['init']:
            bad.append('init')
        if (sa['x'] is None) != (st[j]['x'] is None) or (sa['x'] is not None and
                                                          float(np.max(np.abs(sa['x'] - st[j]['x']))) > tol):
            bad.append('x')
        if len(sa['cos_hist']) != len(st[j]['cos_hist']) or \
                (sa['cos_hist'] and float(np.max(np.abs(np.subtract(sa['cos_hist'], st[j]['cos_hist'])))) > 1e-9):
            bad.append('cos_hist')
        if diff > tol or bad:
            ok = False
            out(f'  FAIL {label} round {d["round"]} layer {j}: max |diff| {diff:.3e}, state mismatch {bad}')
    for k in d['head_keys']:
        if float(np.max(np.abs(new[k] - d['global_after'][k]))) > tol:
            ok = False
            out(f'  FAIL {label} round {d["round"]} head key {k} changed differently')
    out(f'  {label:6s} round {d["round"]:3d}: max |reference - code| over layers {worst:.3e} -> {"PASS" if ok else "FAIL"}')
    return ok, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dump_dir')
    ap.add_argument('--tol', type=float, default=1e-6)
    a = ap.parse_args()
    files = sorted(Path(a.dump_dir).glob('server_round*.pt'))
    if not files:
        print('no dumps found')
        sys.exit(2)
    dumps = [torch.load(f) for f in files]
    c = dumps[0]['cfg']
    if not (c['mode'] == 'adaptive' and c['kalman'] and c['stage2'] == 's2' and c['contributor_rule'] == 'uploaded'):
        print(f'unsupported configuration for the reference: {c}')
        sys.exit(2)
    allok, chain, prev = True, None, None
    for d in dumps:
        ok, _ = compare(d, d['states_before'], a.tol, print, 'single')
        allok &= ok
        if chain is None or prev is None or d['round'] != prev + 1:
            chain = d['states_before']
        ok, chain = compare(d, chain, a.tol, print, 'chain')
        allok &= ok
        prev = d['round']
    print(f'V3: {len(dumps)} rounds, {"PASS" if allok else "FAIL"}')
    sys.exit(0 if allok else 1)


if __name__ == '__main__':
    main()
