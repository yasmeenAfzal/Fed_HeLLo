"""Independent numpy reference of the FedPRISM (S2) server step (docs/VALIDATION.md V3).

Written from docs/PRISM.md "Frozen method specification: the FedPRISM (S2) server step" ONLY. It imports no project
code (numpy and scipy.stats only). One call = one round for every layer:

    new_global, new_states, applied = server_step(global_before, uploads, pi, n, tiers, layer_keys, states, cfg)

global_before : {key: ndarray}        LoRA tensors (and head keys) before the round
uploads       : [ {key: delta ndarray} ] one dict per selected client, only the layers it trained
pi            : [ ndarray(l) ]         inclusion probabilities per selected client
n, tiers      : per selected client
layer_keys    : {j: [keys of block j]}; head_keys: keys aggregated by plain averaging
states        : {j: dict} with keys sigma2, sigma2_tier, b, x, P, Q, Q_raw, init, cos_hist, prev_z (None = fresh)
cfg           : weighting, beta_agg, kmin, trust, rho, per_tier (bool), window, min_n, alpha
"""
import copy

import numpy as np
from scipy.stats import t as student_t


def fresh_state():
    return dict(sigma2=None, sigma2_tier=None, b=None, x=None, P=None, Q=None, Q_raw=None, init=False,
                cos_hist=[], prev_z=None)


def _ema(old, new, beta):
    return float(new) if old is None else beta * old + (1.0 - beta) * float(new)


def _disp(D):
    m = D.mean(0)
    return float(((D - m) ** 2).sum() / (D.shape[0] - 1))


def _tier_disp(D, tiers):
    ss, nt = 0.0, 0
    for t in np.unique(tiers):
        Dt = D[tiers == t]
        ss += float(((Dt - Dt.mean(0)) ** 2).sum())
        nt += 1
    den = D.shape[0] - nt
    return ss / den if den >= 1 else None


def layer_step(D, omega, pi, tiers, st, cfg):
    """Spec items 1-7 for one layer. Returns (applied vector or None, new state)."""
    st = copy.deepcopy(st)
    C = D.shape[0]
    if C == 0:                                                         # item 1
        if st['init']:
            st['P'] = st['P'] + st['Q']
        return None, st
    w3 = omega / omega.sum()                                           # item 2
    r = omega / pi
    wh = r / r.sum()
    if C >= 2:                                                         # item 3
        st['sigma2'] = _ema(st['sigma2'], _disp(D), cfg['beta_agg'])
        if cfg['per_tier']:
            td = _tier_disp(D, tiers)
            if td is not None:
                st['sigma2_tier'] = _ema(st['sigma2_tier'], td, cfg['beta_agg'])
        s2 = st['sigma2_tier'] if (cfg['per_tier'] and st['sigma2_tier'] is not None) else st['sigma2']
        diff = (wh - w3) @ D
        st['b'] = _ema(st['b'], max(float(diff @ diff) - s2 * float(((wh - w3) ** 2).sum()), 0.0), cfg['beta_agg'])
    s2 = st['sigma2_tier'] if (cfg['per_tier'] and st['sigma2_tier'] is not None) else st['sigma2']
    if s2 is None:                                                     # item 4
        lam = 0.0
    else:
        b = st['b']
        num = b + s2 * (np.sum(w3 * w3) - np.sum(w3 * wh))
        den = b + s2 * np.sum((wh - w3) ** 2)
        lam = 0.0 if den <= 1e-12 * (b + s2 * np.sum(w3 * w3 + wh * wh)) else float(np.clip(num / den, 0.0, 1.0))
    wf = (1.0 - lam) * w3 + lam * wh
    A = wf @ D
    if C >= 2:                                                         # item 5
        v = _disp(D) * float(np.sum(wf ** 2))
        a2 = float(A @ A)
        s1 = 1.0 if a2 <= 0 else max(0.0, 1.0 - v / a2)
        s1_out = s1 * A
    else:
        s1_out = A
    if st['prev_z'] is not None and st['prev_z'].shape == A.shape:      # item 6
        na, nb = np.linalg.norm(A), np.linalg.norm(st['prev_z'])
        if na > 0 and nb > 0:
            st['cos_hist'] = (st['cos_hist'] + [float(A @ st['prev_z']) / (na * nb)])[-cfg['window']:]
    st['prev_z'] = A.copy()
    h = np.asarray(st['cos_hist'])
    if h.size < cfg['min_n']:
        gate = False
    else:
        sd = h.std(ddof=1)
        gate = bool(h.mean() > 0) if sd <= 0 else \
            bool(h.mean() / (sd / np.sqrt(h.size)) > student_t.ppf(1 - cfg['alpha'], h.size - 1))
    if not st['init']:                                                 # item 7
        if st['sigma2'] is not None:
            R = st['sigma2'] * float(np.sum(wf ** 2))
            st['x'] = A.astype(np.float32)
            st['P'] = st['Q'] = st['Q_raw'] = R
            st['init'] = True
        return (A if gate else s1_out), st
    R = st['sigma2'] * float(np.sum(wf ** 2))
    x = st['x'].astype(np.float64)
    P_prev = st['P']
    P_pred = P_prev + st['Q']
    K = max(P_pred / (P_pred + R), cfg['kmin']) if P_pred + R > 0 else 1.0
    innov = A - x
    x = x + K * innov
    st['P'] = (1.0 - K) * P_pred
    st['Q_raw'] = (1.0 - cfg['rho']) * st['Q_raw'] + cfg['rho'] * (float(innov @ innov) - R - P_prev)
    st['Q'] = max(st['Q_raw'], 1e-3 * R)
    kal = x * min(1.0, cfg['trust'] * np.linalg.norm(A) / max(np.linalg.norm(x), 1e-12))
    st['x'] = x.astype(np.float32)
    st['K'] = K
    return (kal if gate else s1_out), st


def server_step(global_before, uploads, pi, n, tiers, layer_keys, head_keys, states, cfg):
    """Spec item 8 around layer_step for every layer."""
    s = len(uploads)
    n = np.asarray(n, dtype=np.float64)
    omega = np.full(s, 1.0 / s) if cfg['weighting'] == 'uniform' else n / n.sum()
    tiers = np.asarray(tiers)
    new = {k: v.astype(np.float64).copy() for k, v in global_before.items()}
    new_states, applied = {}, {}
    for j, keys in layer_keys.items():
        idx = [i for i, u in enumerate(uploads) if all(k in u for k in keys)]
        D = np.stack([np.concatenate([uploads[i][k].astype(np.float64).ravel() for k in keys]) for i in idx]) \
            if idx else np.zeros((0, 1))
        p = np.array([pi[i][j] for i in idx], dtype=np.float64)
        upd, new_states[j] = layer_step(D, omega[idx] if idx else np.zeros(0), p, tiers[idx] if idx else tiers[:0],
                                        states.get(j) or fresh_state(), cfg)
        applied[j] = upd
        if upd is not None:
            off = 0
            for k in keys:
                m = global_before[k].size
                new[k] = global_before[k].astype(np.float64) + upd[off:off + m].reshape(global_before[k].shape)
                off += m
    for k in head_keys:
        up = [i for i, u in enumerate(uploads) if k in u]
        if up:
            w = np.full(len(up), 1.0 / len(up)) if cfg['weighting'] == 'uniform' else n[up] / n[up].sum()
            new[k] = global_before[k].astype(np.float64) + sum(wi * uploads[i][k] for wi, i in zip(w, up))
    return new, new_states, applied
