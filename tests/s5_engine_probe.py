"""CP-10d 0044 test helper: run main.py (the real engine path) with utils.prism.PrismLayerState.step observed.

    python tests/s5_engine_probe.py <out.jsonl> --config_name <conf> --seed 0

Every step call of every module appends one JSON line to <out.jsonl>: the flags the state was built with, |C|, and the
largest deviation of the applied update from the docs/ALGORITHM.md section 8 formula of that flag combination,
recomputed here from the call's inputs alone (D, omega) and an independent shadow of the state (no project code is used
for the expectation). Nothing in the engine is changed; the wrapper calls the original method and returns its result.
"""
import json
import os
import runpy
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT = sys.argv.pop(1)

from utils import prism  # noqa: E402

_orig = prism.PrismLayerState.step
RHO = float(os.environ.get('S5_PROBE_RHO', '0.05'))   # negative control only: a wrong Q rate in the shadow
_shadow = {}


def _expected(st, sh, D, omega):
    """(expected update or None, sh) from the formulas of ALGORITHM.md sections 2.7 / 8 for meanonly, s1only, nogate."""
    C = D.shape[0]
    if C == 0:
        if sh['init']:
            sh['P'] = sh['P'] + sh['Q']
        return None
    w = omega / omega.sum()
    z = w @ D
    v = None
    if C >= 2:
        v = float(((D - D.mean(0)) ** 2).sum() / (C - 1))
        sh['s2'] = v if sh['s2'] is None else 0.9 * sh['s2'] + 0.1 * v
    if not st.kalman and st.stage2 is None:                      # A5': mean only
        return z
    if not st.kalman and st.stage2 == 's1':                      # A5: S1 shrinkage every round
        if C < 2:
            return z
        a2 = float(z @ z)
        return z if a2 <= 0 else max(0.0, 1.0 - v * float(w @ w) / a2) * z
    if st.kalman and st.stage2 is None:                          # A4: Kalman every round, no gate
        if not sh['init']:
            if sh['s2'] is not None:
                R = sh['s2'] * float(w @ w)
                sh.update(x=z.astype(np.float32), P=R, Q=R, Qr=R, init=True)
            return z
        R = sh['s2'] * float(w @ w)
        x = sh['x'].astype(np.float64)
        Pp = sh['P'] + sh['Q']
        K = max(Pp / (Pp + R), 0.2) if Pp + R > 0 else 1.0
        e = z - x
        x = x + K * e
        sh['Qr'] = (1 - RHO) * sh['Qr'] + RHO * (float(e @ e) - R - sh['P'])
        sh['P'] = (1 - K) * Pp
        sh['Q'] = max(sh['Qr'], 1e-3 * R)
        sh['x'] = x.astype(np.float32)
        return x * min(1.0, 2.0 * np.linalg.norm(z) / max(np.linalg.norm(x), 1e-12))
    raise AssertionError(f'unexpected flags kalman={st.kalman} stage2={st.stage2}')


def step(self, D, omega, pi, tiers, mode='adaptive', round_=None):
    out = _orig(self, D, omega, pi, tiers, mode=mode, round_=round_)
    sh = _shadow.setdefault(id(self), dict(s2=None, init=False, x=None, P=None, Q=None, Qr=None))
    Dn = np.asarray(D.detach().double().numpy() if torch.is_tensor(D) else D, dtype=np.float64)
    exp = _expected(self, sh, Dn, np.asarray(omega, dtype=np.float64))
    if exp is None or out is None:
        dev = 0.0 if (exp is None and out is None) else float('inf')
        norm = 0.0
    else:
        o = out.double().numpy()
        dev = float(np.max(np.abs(o - exp)) / max(1e-12, float(np.max(np.abs(exp)))))
        norm = float(np.linalg.norm(o))
    with open(OUT, 'a') as f:
        f.write(json.dumps({'round': round_, 'C': int(Dn.shape[0]), 'kalman': bool(self.kalman), 'stage2': self.stage2,
                            'mode': mode, 'rel_dev': dev, 'applied_norm': norm, 'cos_hist': len(self.cos_hist),
                            'gate': 's2_gate' in self.last, 'kf_init': bool(self.kf_init)}) + '\n')
    return out


prism.PrismLayerState.step = step

# FedHera's server rule with FedAvgM (ablation A1m): recompute b and Delta W from the call's inputs, independently
import algorithms.engine.ffm_fedhera as E  # noqa: E402
_orig_srv = E.fedhera_server_update
_buf = {}


def server_update(dense, deltas, w, momentum=0.0, server_lr=1.0, buf=None):
    before = {k: v.double().clone() for k, v in dense.items()}
    s_ = {k: torch.zeros_like(v) for k, v in before.items()}
    for wi, (_, d, _) in zip(w, deltas):
        for k, v in d.items():
            s_[k] = s_[k] + float(wi) * v.double()
    if momentum > 0:
        for k in s_:
            _buf[k] = momentum * _buf[k] + s_[k] if k in _buf else s_[k]
        exp = {k: before[k] + server_lr * _buf[k] for k in before}
    else:
        exp = {k: before[k] + s_[k] for k in before}
    _orig_srv(dense, deltas, w, momentum, server_lr, buf)
    dev = max(float((dense[k].double() - exp[k]).abs().max()) / max(1e-12, float(exp[k].abs().max())) for k in exp)
    upd = float(torch.sqrt(sum(((dense[k].double() - before[k]) ** 2).sum() for k in before)))
    with open(OUT, 'a') as f:
        f.write(json.dumps({'server_update': True, 'momentum': momentum, 'server_lr': server_lr, 'rel_dev': dev,
                            'update_norm': upd}) + '\n')


E.fedhera_server_update = server_update
sys.argv[0] = os.path.join(REPO, 'main.py')
runpy.run_path(sys.argv[0], run_name='__main__')
