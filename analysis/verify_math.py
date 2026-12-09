#!/usr/bin/env python3
"""CP-M numerical verification of the FedPRISM maths (PART 1 of the spec).

CPU only, numpy + scipy, no repository imports. Every check uses its own
np.random.Generator seeded from (base_seed, check_id), so the script is
deterministic and does not touch the global numpy RNG except in check 7,
which by design exercises numpy's legacy np.random.choice (the sampler used
by Fed-HeLLo's GD-HLA allocation) through a private RandomState instance.

Usage:  python analysis/verify_math.py [--seed 0] [--quick]
Exit code 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize


# --------------------------------------------------------------------------
# Reference implementations of the PART 1 formulas (independent of the repo)
# --------------------------------------------------------------------------

def lambda_star(b: float, s2: float, w3: np.ndarray, wh: np.ndarray) -> float:
    """Spec §1.4 (rev. 8): MSE-optimal blend weight, clipped to [0, 1], with the
    relative guard: 0 if den <= 1e-12 * (b + s2 * sum(w3^2 + wh^2))."""
    num = b + s2 * (np.sum(w3 * w3) - np.sum(w3 * wh))
    den = b + s2 * np.sum((wh - w3) ** 2)
    if den <= 1e-12 * (b + s2 * np.sum(w3 * w3 + wh * wh)):
        return 0.0
    return float(np.clip(num / den, 0.0, 1.0))


def lambda_old(b: float, s2: float, w3: np.ndarray, wh: np.ndarray) -> float:
    """Previous (revision <= 4) formula b / (b + v), v = s2 * sum (wh - w3)^2."""
    v = s2 * np.sum((wh - w3) ** 2)
    return float(np.clip(b / (b + v + 1e-12), 0.0, 1.0))


def blend_mse(lam, b: float, s2: float, w3: np.ndarray, wh: np.ndarray):
    """Spec §1.4: MSE(lambda) = (1-l)^2 b + s2 * sum((1-l) w3 + l wh)^2.
    lam may be a scalar or a 1-D array (vectorised grid)."""
    lam = np.asarray(lam, dtype=np.float64)
    w = (1.0 - lam)[..., None] * w3 + lam[..., None] * wh
    return (1.0 - lam) ** 2 * b + s2 * np.sum(w * w, axis=-1)


def water_fill(s: np.ndarray, c: float, eps: float, tol: float = 1e-12) -> np.ndarray:
    """Spec §1.5 B: pi = clip(lam * s, eps, 1) with sum(pi) = c, lam by bisection."""
    l = s.shape[0]
    assert l * eps <= c + 1e-15 and c <= l + 1e-15, "need l*eps <= c <= l"
    if c >= l:
        return np.ones(l)
    pos = s[s > 0]
    if pos.size == 0:                     # F5: all scores zero -> uniform
        return np.full(l, c / l)
    hi = 1e12 / pos.min()                 # F5: smallest POSITIVE score
    lo = 0.0
    total = lambda lam: np.clip(lam * s, eps, 1.0).sum()
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if total(mid) < c:
            lo = mid
        else:
            hi = mid
        if abs(total(hi) - c) <= tol and abs(total(lo) - c) <= tol:
            break
    pi = np.clip(hi * s, eps, 1.0)
    return pi


def systematic_pps(pi: np.ndarray, c: int, rng: np.random.Generator) -> np.ndarray:
    """Spec §1.5 C: randomized systematic PPS. Returns sorted selected indices."""
    l = pi.shape[0]
    perm = rng.permutation(l)
    p = pi[perm]
    cs = np.cumsum(p)
    cs *= c / cs[-1]                      # remove floating-point drift
    u = rng.random()
    points = u + np.arange(c)
    # unit k covers [cs[k-1], cs[k]); searchsorted(side='right') finds it
    idx = np.searchsorted(cs, points, side="right")
    idx = np.minimum(idx, l - 1)
    return np.sort(perm[idx])


def systematic_pps_batch(pi: np.ndarray, c: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Vectorised version of systematic_pps for n independent draws.
    Returns a {0,1} mask of shape [n, l] with exactly c ones per row."""
    l = pi.shape[0]
    perm = np.argsort(rng.random((n, l)), axis=1)                 # uniform random permutations
    cs = np.cumsum(pi[perm], axis=1)
    cs *= c / cs[:, -1:]
    pts = rng.random((n, 1)) + np.arange(c)[None, :]
    idx = np.minimum((cs[:, None, :] <= pts[:, :, None]).sum(-1), l - 1)  # searchsorted side='right'
    sel = np.take_along_axis(perm, idx, axis=1)
    mask = np.zeros((n, l))
    np.put_along_axis(mask, sel, 1.0, axis=1)
    return mask


def successive_sampling_pi(q: np.ndarray, c: int) -> np.ndarray:
    """Exact first-order inclusion probabilities of successive sampling
    (draw proportional to q among the not-yet-drawn items, c times), by DP
    over bitmasks. f(S) = P(the first |S| draws are exactly the set S)."""
    l = q.shape[0]
    assert l <= 20
    n = 1 << l
    masks = np.arange(n, dtype=np.int64)
    bits = ((masks[:, None] >> np.arange(l)) & 1).astype(np.float64)
    Q = bits @ q                                   # mass of each subset
    pc = bits.sum(1).astype(np.int64)
    f = np.zeros(n)
    f[0] = 1.0
    for k in range(1, c + 1):
        mk = masks[pc == k]
        acc = np.zeros(mk.shape[0])
        for j in range(l):
            has = (mk >> j) & 1
            sel = has.astype(bool)
            prev = mk[sel] ^ (1 << j)
            acc[sel] += f[prev] * q[j] / (1.0 - Q[prev])
        f[mk] = acc
    final = pc == c
    return (bits[final] * f[final, None]).sum(0)


# --------------------------------------------------------------------------
# Check harness
# --------------------------------------------------------------------------

@dataclass
class Result:
    cid: str
    name: str
    passed: bool
    detail: str
    seconds: float = 0.0
    extra: Dict[str, object] = field(default_factory=dict)


def gen(seed: int, cid: int) -> np.random.Generator:
    return np.random.default_rng([seed, 7919, cid])


# 1 ------------------------------------------------------------------------
def _ht_sim(rng, omega, budgets, l, d, draws, noise, chunk=20000):
    s = omega.shape[0]
    g = rng.lognormal(0.0, 0.6, size=l)                          # layer scale
    mu = rng.normal(size=(l, d))
    delta = g[None, :, None] * (mu[None] + noise * rng.normal(size=(s, l, d)))
    T = np.einsum("i,ijd->jd", omega, delta)
    scores = np.sqrt(np.mean(np.sum(delta ** 2, -1), 0))          # RMS norm per layer
    pis = np.stack([water_fill(scores, float(c), 0.05) for c in budgets])
    acc_ht = np.zeros((l, d))
    acc_3 = np.zeros((l, d))
    done = 0
    while done < draws:
        n = min(chunk, draws - done)
        m = np.stack([systematic_pps_batch(pis[i], int(c), n, rng) for i, c in enumerate(budgets)], 1)  # [n,s,l]
        acc_ht += np.einsum("nij,ijd->jd", omega[None, :, None] * m / pis[None], delta)
        w3 = omega[None, :, None] * m
        w3 = w3 / w3.sum(1, keepdims=True)                         # the c=l client contributes to every layer
        acc_3 += np.einsum("nij,ijd->jd", w3, delta)
        done += n
    nT = np.linalg.norm(T, axis=1)
    rel = np.linalg.norm(acc_ht / draws - T, axis=1) / nT
    rel3 = np.linalg.norm(acc_3 / draws - T, axis=1) / nT
    var = np.einsum("i,ij->j", omega ** 2, np.sum(delta ** 2, -1) * (1 - pis) / pis)
    se = np.sqrt(var / draws) / nT
    return rel, rel3, se


def check_ht(seed: int, quick: bool) -> Result:
    """HT conditional unbiasedness. S_t fixed (10 clients, RoC 6:3:1 budgets
    3/6/12 of l = 12 layers), deltas fixed (A1), per-client fixed-size
    systematic-PPS masks with water-filled pi (eps = 0.05) (A2), scores = RMS
    layer norm (Component B's design), --weighting uniform.
    The Monte Carlo standard error predicted from the exact HT variance
    sum_i omega_i^2 ||delta_ij||^2 (1-pi_ij)/pi_ij is printed for every run.
    At the spec's 20,000 draws that s.e. is itself close to 1% for layers at
    the eps floor ((1-pi)/pi = 19), so the 1% bound has no power there.
    DEVIATION D1 (needs approval): pass criterion = max layer rel. error < 1%
    at 200,000 draws (s.e. about 0.3%); the 20,000-draw figure is reported.
    Diagnostics: --weighting samples at 200,000 draws, and a negative control
    (Eq. 3 in the same draws, expected >> 1%)."""
    rng = gen(seed, 1)
    s, l, d = 10, 12, 64
    budgets = np.array([3] * 6 + [6] * 3 + [12] * 1)
    om_u = np.full(s, 1.0 / s)
    big = 40000 if quick else 200000
    rel20, _, se20 = _ht_sim(gen(seed, 101), om_u, budgets, l, d, 20000, 0.5)
    rel, rel3, se = _ht_sim(gen(seed, 102), om_u, budgets, l, d, big, 0.5)
    n_i = rng.integers(50, 500, size=s).astype(float)
    rel_s, rel3_s, se_s = _ht_sim(gen(seed, 103), n_i / n_i.sum(), budgets, l, d, big, 0.5)
    ok = bool(rel.max() < 0.01 and rel_s.max() < 0.01)
    return Result("1", "HT conditional unbiasedness", ok,
                  f"uniform omega: {big} draws max layer ||mean(AHT)-T||/||T|| = {rel.max():.4f} (< 0.01; "
                  f"pred. MC s.e. max {se.max():.4f}); at the spec's 20000 draws: {rel20.max():.4f} "
                  f"(pred. s.e. max {se20.max():.4f}). samples omega, {big} draws: {rel_s.max():.4f} (< 0.01; "
                  f"pred. s.e. {se_s.max():.4f}). Negative control Eq.3 max rel. error {rel3.max():.3f} / {rel3_s.max():.3f}")


# 2 ------------------------------------------------------------------------
def check_lambda(seed: int, quick: bool) -> Result:
    rng = gen(seed, 2)
    cases = 300 if quick else 2000
    grid = np.linspace(0.0, 1.0, 10001)                           # step 1e-4
    worst_gap, worst_end, worst_old = 0.0, -np.inf, 0.0
    for _ in range(cases):
        C = int(rng.integers(2, 12))
        om = rng.lognormal(0, 1, size=C)
        pi = rng.uniform(0.05, 1.0, size=C)
        w3 = om / om.sum()
        wh = (om / pi) / (om / pi).sum()
        b = float(rng.lognormal(-2, 2))
        s2 = float(rng.lognormal(0, 1.5))
        ls = lambda_star(b, s2, w3, wh)
        m_star = float(blend_mse(ls, b, s2, w3, wh))
        m_grid = float(blend_mse(grid, b, s2, w3, wh).min())
        m0 = float(blend_mse(0.0, b, s2, w3, wh))
        m1 = float(blend_mse(1.0, b, s2, w3, wh))
        worst_gap = max(worst_gap, m_star - m_grid)               # >0 means closed form worse
        worst_end = max(worst_end, m_star - min(m0, m1))
        mo = float(blend_mse(lambda_old(b, s2, w3, wh), b, s2, w3, wh))
        worst_old = max(worst_old, mo / m_star - 1.0)
    ok = worst_gap <= 1e-6 and worst_end <= 1e-12
    return Result("2", "lambda* is the minimiser", ok,
                  f"{cases} cases: max[MSE(l*)-min_grid MSE] = {worst_gap:.2e} (<= 1e-6); "
                  f"max[MSE(l*)-min(MSE0,MSE1)] = {worst_end:.2e} (<= 0); "
                  f"old b/(b+v) worst excess MSE in these cases = {100*worst_old:.1f}%",
                  extra={"old_formula_worst_excess": worst_old})


# 3 ------------------------------------------------------------------------
def check_bhat(seed: int, quick: bool) -> Result:
    """Identity E||AH-A3||^2 = b + s2 * sum(wh-w3)^2 with b = ||sum (wh-w3) m_i||^2,
    i.e. the noise correction with TRUE sigma2 is unbiased. Contributors have
    client-specific means m_i (tier-dependent), eps iid with E||eps||^2 = s2.
    Also reports (not a pass criterion) the plug-in bias when sigma2 is replaced
    by the unbiased dispersion estimate, which absorbs the spread of the m_i."""
    rng = gen(seed, 3)
    draws = 20000 if quick else 100000
    C, d = 8, 32
    s2 = 2.0
    pi = np.array([0.25] * 4 + [0.5] * 3 + [1.0])
    om = np.full(C, 1.0 / C)
    w3 = om / om.sum()
    wh = (om / pi) / (om / pi).sum()
    dw = wh - w3
    tier_mean = rng.normal(size=(3, d)) * 0.15
    m = np.concatenate([np.repeat(tier_mean[:1], 4, 0), np.repeat(tier_mean[1:2], 3, 0), tier_mean[2:3]])
    b_true = float(np.sum((dw @ m) ** 2))
    eps = rng.normal(size=(draws, C, d)) * np.sqrt(s2 / d)
    delta = m[None] + eps
    diff = np.einsum("i,nid->nd", dw, delta)
    raw_true = np.sum(diff ** 2, 1) - s2 * np.sum(dw ** 2)
    dbar = delta.mean(1, keepdims=True)
    s2_hat = np.sum((delta - dbar) ** 2, axis=(1, 2)) / (C - 1)
    raw_plug = np.sum(diff ** 2, 1) - s2_hat * np.sum(dw ** 2)
    rel = abs(raw_true.mean() - b_true) / b_true
    spread = float(np.sum((m - m.mean(0)) ** 2) / (C - 1))
    plug_rel = (raw_plug.mean() - b_true) / b_true
    clipped_rel = (np.maximum(raw_plug, 0).mean() - b_true) / b_true
    ok = rel < 0.02
    return Result("3", "b_hat noise correction unbiased (true sigma2)", ok,
                  f"{draws} draws: |E[raw b_hat]-b|/b = {rel:.4f} (< 0.02). "
                  f"[finding F1] plug-in sigma2_hat: rel. bias {plug_rel:+.3f} "
                  f"(predicted {-np.sum(dw**2)*spread/b_true:+.3f}); after max(.,0): {clipped_rel:+.3f}",
                  extra={"plugin_rel_bias": plug_rel, "clipped_rel_bias": clipped_rel})


# 4 ------------------------------------------------------------------------
def check_dispersion(seed: int, quick: bool) -> Result:
    rng = gen(seed, 4)
    draws = 20000 if quick else 100000
    worst = 0.0
    for C in (2, 3, 5, 10):
        d, s2 = 16, 0.37
        mu = rng.normal(size=d)
        delta = mu + rng.normal(size=(draws, C, d)) * np.sqrt(s2 / d)
        est = np.sum((delta - delta.mean(1, keepdims=True)) ** 2, axis=(1, 2)) / (C - 1)
        worst = max(worst, abs(est.mean() - s2) / s2)
    return Result("4", "unbiased dispersion estimator", worst < 0.02,
                  f"|C| in {{2,3,5,10}}, {draws} draws each: max rel. error = {worst:.4f} (< 0.02)")


# 5 ------------------------------------------------------------------------
def kkt_certificate(s: np.ndarray, pi: np.ndarray, c: float, eps: float, rtol: float = 1e-8) -> bool:
    """Convex optimality certificate for min sum s^2/pi, sum pi = c, eps <= pi <= 1:
    there is mu with s^2/pi^2 = mu on free coords, <= mu at the lower bound,
    >= mu at the upper bound (stationarity of the Lagrangian with box multipliers)."""
    g = (s * s) / (pi * pi)
    lo = pi <= eps * (1 + 1e-12)
    hi = pi >= 1 - 1e-12
    free = ~(lo | hi)
    if abs(pi.sum() - c) > 1e-9:
        return False
    if free.any():
        mu = g[free].mean()
        if np.abs(g[free] - mu).max() > rtol * mu:
            return False
        return bool(np.all(g[lo] <= mu * (1 + rtol)) and np.all(g[hi] >= mu * (1 - rtol)))
    # no free coordinate: need max over lower-bound g <= min over upper-bound g
    return bool((g[lo].max() if lo.any() else -np.inf) <= (g[hi].min() if hi.any() else np.inf) * (1 + rtol))


def check_waterfill(seed: int, quick: bool) -> Result:
    """KKT water-filling vs scipy SLSQP. Scores are normalised by their maximum
    (same argmin, objective scaled by a constant) because SLSQP's line search is
    unreliable for objectives of order 1e5; SLSQP is restarted from its own
    iterate up to 5 times until it reports success with |sum - c| < 1e-10."""
    rng = gen(seed, 5)
    n_inst = 60 if quick else 200
    worst_gap, worst_viol, worst_sl_viol, cert_fail, not_conv = 0.0, 0.0, 0.0, 0, 0
    for _ in range(n_inst):
        l = int(rng.integers(4, 33))
        eps = float(rng.choice([0.01, 0.05, 0.1]))
        c = int(rng.integers(max(int(np.ceil(l * eps)), 1), l + 1))
        s = rng.lognormal(0, rng.uniform(0.1, 2.0), size=l)
        s = s / s.max()
        pi = water_fill(s, c, eps)
        obj = lambda p: float(np.sum(s * s / p))
        f_k = obj(pi)
        worst_viol = max(worst_viol, abs(pi.sum() - c), max(0.0, eps - pi.min()), max(0.0, pi.max() - 1.0))
        if not kkt_certificate(s, pi, c, eps):
            cert_fail += 1
        x = np.full(l, c / l)
        for _ in range(5):
            res = minimize(obj, x, jac=lambda p: -(s * s) / (p * p), method="SLSQP",
                           bounds=[(eps, 1.0)] * l,
                           constraints=[{"type": "eq", "fun": lambda p: p.sum() - c,
                                         "jac": lambda p: np.ones(l)}],
                           options={"ftol": 1e-16, "maxiter": 5000})
            x = np.clip(res.x, eps, 1.0)
            if res.success and abs(x.sum() - c) < 1e-10:
                break
        else:
            not_conv += 1
        worst_sl_viol = max(worst_sl_viol, abs(x.sum() - c))
        worst_gap = max(worst_gap, abs(f_k - obj(x)) / f_k)
    # F5 edge cases: some zero scores, all zero scores
    edge_ok = True
    for l, c, eps in ((12, 4, 0.05), (20, 7, 0.01)):
        sz = rng.lognormal(0, 1, size=l)
        sz[:3] = 0.0
        pz = water_fill(sz, c, eps)
        edge_ok &= abs(pz.sum() - c) < 1e-10 and np.all(pz[:3] == eps) and pz.min() >= eps and pz.max() <= 1
        pu = water_fill(np.zeros(l), c, eps)
        edge_ok &= np.allclose(pu, c / l)
    ok = worst_gap < 1e-6 and worst_viol < 1e-10 and cert_fail == 0 and bool(edge_ok)
    return Result("5", "water-filling vs SLSQP", ok,
                  f"{n_inst} instances (l 4..32, eps in {{.01,.05,.1}}): max rel. objective gap = {worst_gap:.1e} (< 1e-6); "
                  f"KKT constraint violation max {worst_viol:.1e}; KKT optimality certificate failed in {cert_fail}; "
                  f"SLSQP flagged non-converged after restarts in {not_conv} (its max |sum-c| {worst_sl_viol:.1e}); "
                  f"F5 edge cases (zero scores -> eps, all-zero -> uniform c/l): {'OK' if edge_ok else 'FAILED'}")


# 6 ------------------------------------------------------------------------
def check_pps(seed: int, quick: bool) -> Result:
    rng = gen(seed, 6)
    draws = 10000 if quick else 50000
    l, worst, worst_b, bad = 24, 0.0, 0.0, 0
    for c in (3, 8, 12, 20):
        s = rng.lognormal(0, 1.0, size=l)
        pi = water_fill(s, c, 0.05)
        cnt = np.zeros(l)
        for _ in range(draws):
            sel = systematic_pps(pi, c, rng)
            if np.unique(sel).size != c:
                bad += 1
            cnt[sel] += 1
        worst = max(worst, np.abs(cnt / draws - pi).max())
        mb = systematic_pps_batch(pi, c, draws, rng)
        bad += int(np.sum(mb.sum(1) != c))
        worst_b = max(worst_b, np.abs(mb.mean(0) - pi).max())
    ok = bad == 0 and worst < 0.01 and worst_b < 0.01
    return Result("6", "systematic PPS exact size and pi", ok,
                  f"l=24, c in {{3,8,12,20}}, {draws} draws each: draws without exactly c distinct = {bad}; "
                  f"max |freq-pi| = {worst:.4f} (< 0.01); vectorised sampler used by check 1: {worst_b:.4f}")


# 7 ------------------------------------------------------------------------
def check_numpy_choice(seed: int, quick: bool) -> Result:
    rng = gen(seed, 7)
    draws = 10000 if quick else 50000
    rs = np.random.RandomState(seed)          # same algorithm as np.random.choice
    worst = 0.0
    cfgs = [(12, 4), (16, 8), (20, 6)] if not quick else [(12, 4), (16, 8)]
    for l, c in cfgs:
        q = rng.lognormal(0, 1.0, size=l)
        q /= q.sum()
        pi_dp = successive_sampling_pi(q, c)
        assert abs(pi_dp.sum() - c) < 1e-9
        cnt = np.zeros(l)
        for _ in range(draws):
            cnt[rs.choice(l, size=c, replace=False, p=q)] += 1
        worst = max(worst, np.abs(cnt / draws - pi_dp).max())
    return Result("7", "exact pi of np.random.choice(replace=False,p) by DP", worst < 0.01,
                  f"(l,c) in {cfgs}, {draws} MC draws each: max |MC - DP| = {worst:.4f} (< 0.01)")


# 8 ------------------------------------------------------------------------
def kalman_run(T_noise_Q: float, R: float, steps: int, d: int, rng, estimate_q: bool,
               kmin: float, q_init: float):
    """Scalar-trace Kalman of §1.5 E on a d-dim isotropic local-level model.
    Returns (empirical post-update MSE after burn-in, final Q estimate)."""
    T = np.zeros(d)
    x = np.zeros(d)
    P, Q = 1.0, q_init
    errs = []
    burn = steps // 5
    for t in range(steps):
        T = T + rng.normal(size=d) * np.sqrt(T_noise_Q / d)
        A = T + rng.normal(size=d) * np.sqrt(R / d)
        P_pred = P + Q
        K = max(P_pred / (P_pred + R), kmin)
        innov = A - x
        x = x + K * innov
        P = (1 - K) * P_pred
        if estimate_q:
            Q = 0.95 * Q + 0.05 * max(float(innov @ innov) - R, 1e-3)
        if t >= burn:
            errs.append(float(np.sum((x - T) ** 2)))
    return float(np.mean(errs)), Q


def check_kalman(seed: int, quick: bool) -> Result:
    rng = gen(seed, 8)
    steps = 20000 if quick else 60000
    worst = 0.0
    rows = []
    for Qt, R in ((0.1, 1.0), (1.0, 1.0), (0.01, 2.0)):
        mse, _ = kalman_run(Qt, R, steps, 16, rng, estimate_q=False, kmin=0.0, q_init=Qt)
        Pp = (Qt + np.sqrt(Qt * Qt + 4 * Qt * R)) / 2
        Pf = Pp * R / (Pp + R)
        rel = abs(mse - Pf) / Pf
        worst = max(worst, rel)
        rows.append(f"Q={Qt},R={R}: MSE {mse:.4f} vs P_f {Pf:.4f}")
    # finding F2: the spec's Q update, run with estimation ON (diagnostic only)
    diag = []
    for Qt, R in ((0.1, 1.0), (0.01, 2.0)):
        steps2 = 20000
        _, Qhat = kalman_run(Qt, R, steps2, 16, rng, estimate_q=True, kmin=0.0, q_init=1.0)
        diag.append(f"true Q={Qt}: Q_hat->{Qhat:.3f}")
    return Result("8", "Kalman steady-state MSE = Riccati P_f", worst < 0.05,
                  "; ".join(rows) + f"; max rel. error {worst:.4f} (< 0.05). "
                  f"[rev. 6 Q-update ON, superseded by check 12]: " + ", ".join(diag))


# 9 ------------------------------------------------------------------------
def check_old_vs_new(seed: int, quick: bool) -> Result:
    rng = gen(seed, 9)
    # explicit example with --weighting samples (unequal n_i)
    n = np.array([500.0, 100.0, 50.0, 20.0])
    pi = np.array([0.25, 0.5, 0.5, 1.0])
    om = n / n.sum()
    w3 = om / om.sum()
    wh = (om / pi) / (om / pi).sum()
    b, s2 = 0.01, 0.1
    ln, lo = lambda_star(b, s2, w3, wh), lambda_old(b, s2, w3, wh)
    mn, mo = float(blend_mse(ln, b, s2, w3, wh)), float(blend_mse(lo, b, s2, w3, wh))
    differ = abs(ln - lo) > 1e-3 and mn < mo
    # uniform weighting: must coincide on random cases
    max_diff = 0.0
    for _ in range(2000):
        C = int(rng.integers(2, 12))
        w3u = np.full(C, 1.0 / C)
        piu = rng.uniform(0.05, 1, size=C)
        whu = (1 / piu) / (1 / piu).sum()
        bb, ss = float(rng.lognormal(-2, 2)), float(rng.lognormal(0, 1.5))
        max_diff = max(max_diff, abs(lambda_star(bb, ss, w3u, whu) - lambda_old(bb, ss, w3u, whu)))
    ok = differ and max_diff < 1e-9
    return Result("9", "corrected vs old lambda (samples vs uniform)", ok,
                  f"samples example n={n.tolist()}, pi={pi.tolist()}, b={b}, s2={s2}: "
                  f"lambda*={ln:.4f} (MSE {mn:.5f}) vs b/(b+v)={lo:.4f} (MSE {mo:.5f}, +{100*(mo/mn-1):.1f}%); "
                  f"uniform: max |difference| over 2000 cases = {max_diff:.1e}",
                  extra={"example": dict(n=n.tolist(), pi=pi.tolist(), b=b, s2=s2,
                                         lam_new=ln, lam_old=lo, mse_new=mn, mse_old=mo)})


# 10 -----------------------------------------------------------------------
def factor_bias_table(s_list, draws, rng, R=16):
    tiers = np.array([4, 8, 16])
    out = []
    for s in s_list:
        r = np.repeat(tiers, [int(s * 0.6), int(s * 0.3), s - int(s * 0.6) - int(s * 0.3)])
        pi = r / R
        om = np.full(s, 1.0 / s)
        # m[n, i] = 1 if client i selected a fixed unit u (by symmetry, any u).
        # exact marginal of selecting r of R uniformly without replacement for unit 0:
        # draw rank of unit 0 in a random permutation -> selected iff rank < r_i
        rank = rng.integers(0, R, size=(draws, s))
        m = (rank < r[None, :]).astype(float)
        num3 = om * m
        den3 = num3.sum(1, keepdims=True)
        numh = om / pi * m
        denh = numh.sum(1, keepdims=True)
        valid = den3[:, 0] > 0
        w3 = np.where(valid[:, None], num3 / np.where(den3 > 0, den3, 1), 0).mean(0)
        wh = np.where(valid[:, None], numh / np.where(denh > 0, denh, 1), 0).mean(0)
        target = om
        tv3 = 0.5 * np.abs(w3 - target).sum()
        h_rel = np.max(np.abs(wh - target) / target)
        per_tier = {int(t): (float(w3[r == t].mean() * s), float(wh[r == t].mean() * s)) for t in tiers}
        out.append((s, tv3, h_rel, per_tier, float(valid.mean())))
    return out


def check_factor(seed: int, quick: bool) -> Result:
    rng = gen(seed, 10)
    msgs, ok = [], True
    # (a) uniform r of R without replacement -> frequency r/R
    draws = 50000 if not quick else 10000
    R = 16
    worst = 0.0
    for r in (1, 4, 8, 13):
        cnt = np.zeros(R)
        for _ in range(draws):
            cnt[rng.choice(R, size=r, replace=False)] += 1
        worst = max(worst, np.abs(cnt / draws - r / R).max())
    ok &= worst < 0.01
    msgs.append(f"(a) max|freq - r/R| = {worst:.4f}")
    # (b) eq3 delta form == plain masked average of trained values
    s, dA, dB = 7, (4, 32), (32, 4)
    thA, thB = rng.normal(size=dA), rng.normal(size=dB)
    trA = thA + rng.normal(size=(s,) + dA) * 0.1
    trB = thB + rng.normal(size=(s,) + dB) * 0.1
    mask = np.array([1, 0, 1, 1, 0, 1, 0], float)
    om = np.full(s, 1.0 / s)
    w = om * mask / (om * mask).sum()
    newA = thA + np.tensordot(w, trA - thA, 1)
    newB = thB + np.tensordot(w, trB - thB, 1)
    avgA = trA[mask == 1].mean(0)
    avgB = trB[mask == 1].mean(0)
    eb = max(np.abs(newA - avgA).max(), np.abs(newB - avgB).max())
    ok &= eb < 1e-12
    msgs.append(f"(b) max|eq3 update - masked mean| = {eb:.1e}")
    # (c) HT weights on both factors
    pi_c = np.array([0.25, 0.25, 0.5, 1.0])
    m_c = np.array([1, 1, 1, 1.0])
    w_ht = (1 / 4) * m_c / pi_c                      # sums to 2.0
    sw = w_ht.sum()
    A0, B0 = rng.normal(size=(2, 8)), rng.normal(size=(8, 2))
    BA_value = (sw * B0) @ (sw * A0)                 # value form, identical client factors
    scale_value = np.linalg.norm(BA_value) / np.linalg.norm(B0 @ A0)
    dA_c, dB_c = rng.normal(size=(2, 8)) * 0.1, rng.normal(size=(8, 2)) * 0.1
    thA_c, thB_c = rng.normal(size=(2, 8)), rng.normal(size=(8, 2))
    newBA = (thB_c + sw * dB_c) @ (thA_c + sw * dA_c)    # delta form, identical deltas
    trueBA = (thB_c + dB_c) @ (thA_c + dA_c)
    first = thB_c @ dA_c + dB_c @ thA_c
    cross = dB_c @ dA_c
    recon = thB_c @ thA_c + sw * first + sw ** 2 * cross
    ok &= abs(scale_value - sw ** 2) < 1e-9 and np.abs(newBA - recon).max() < 1e-12
    msgs.append(f"(c) HT weights sum {sw:.2f}: value form scales B.A by {scale_value:.4f} = (sum w)^2; "
                f"delta form: first-order update x{sw:.2f}, cross term dB.dA x{sw**2:.2f} "
                f"(rel. error of product vs every-client-agrees value {np.linalg.norm(newBA-trueBA)/np.linalg.norm(trueBA):.3f})")
    # (d) budget bias vs ratio bias
    dd = 8000 if quick else 40000
    tab = factor_bias_table([10, 40, 160], dd, rng)
    tvs = [t[1] for t in tab]
    hrel = [t[2] for t in tab]
    ok &= all(tv >= 0.2 for tv in tvs)
    ok &= hrel[0] > hrel[1] > hrel[2] and hrel[2] < 0.05
    msgs.append("(d) s=10/40/160: Eq.3 TV " + " / ".join(f"{x:.3f}" for x in tvs) +
                "; Hajek max rel. err " + " / ".join(f"{x:.3f}" for x in hrel))
    return Result("10", "factor mode (Fed-PLoRA) a-d", bool(ok), "; ".join(msgs),
                  extra={"table_d": tab})


# ==========================================================================
# Revision 7 additions: reference layer-level PRISM pipeline (D + E) and
# checks 11-14. Pure numpy, float64, one layer state per object.
# ==========================================================================

class LayerState:
    """Server state of one inclusion unit (layer), §1.4 + §1.5 E, rev. 7.

    guard: 'relative' -> rev. 8 §1.4 (default): lambda* = 0 if
                         den <= 1e-12 * (b + sigma2 * sum(w3^2 + wh^2)), else num/den
           'fixed'    -> rev. 7 §1.4: num / (den + 1e-12), kept only to show
                         check 13's failure mode"""

    def __init__(self, beta_agg=0.9, kmin=0.2, trust=2.0, rho=0.05,
                 sigma_mode="per_tier", guard="relative", kalman=True):
        self.beta_agg, self.kmin, self.trust, self.rho = beta_agg, kmin, trust, rho
        self.sigma_mode, self.guard, self.kalman = sigma_mode, guard, kalman
        self.sigma2 = None          # pooled dispersion EMA: Kalman R (rev. 9, O1); first observation sets it
        self.sigma2_tier = None     # per_tier dispersion EMA (rev. 10.1): updated only when |C|-T >= 1
        self.b = None
        self.kf_init = False
        self.n_stat = 0             # layer-rounds with |C| >= 2
        self.n_fallback = 0         # of which b_hat / lambda* used the pooled EMA (per_tier not yet observed)
        self.x = None
        self.P = self.Q = self.Q_raw = None
        self.last = {}

    def _ema(self, old, new):
        return new if old is None else self.beta_agg * old + (1 - self.beta_agg) * new

    @staticmethod
    def pooled_dispersion(D: np.ndarray) -> float:
        return float(np.sum((D - D.mean(0)) ** 2) / (D.shape[0] - 1))

    @staticmethod
    def tier_dispersion(D: np.ndarray, tiers: np.ndarray):
        """Pooled within-tier variance (§1.4). Returns None when |C| - T < 1."""
        ss, nt = 0.0, 0
        for t in np.unique(tiers):
            Dt = D[tiers == t]
            ss += float(np.sum((Dt - Dt.mean(0)) ** 2))
            nt += 1
        den = D.shape[0] - nt
        return ss / den if den >= 1 else None

    def sigma2_for_lambda(self):
        """rev. 10.1: per_tier EMA once it has an observation, pooled EMA before that."""
        if self.sigma_mode == "per_tier" and self.sigma2_tier is not None:
            return self.sigma2_tier, False
        return self.sigma2, self.sigma_mode == "per_tier"

    def lam(self, w3, wh) -> float:
        s2, _ = self.sigma2_for_lambda()
        if s2 is None:
            return 0.0
        b = self.b
        num = b + s2 * (np.sum(w3 * w3) - np.sum(w3 * wh))
        den = b + s2 * np.sum((wh - w3) ** 2)
        if self.guard == "fixed":
            return float(np.clip(num / (den + 1e-12), 0.0, 1.0))
        if den <= 1e-12 * (b + s2 * np.sum(w3 * w3 + wh * wh)):
            return 0.0
        return float(np.clip(num / den, 0.0, 1.0))

    def step(self, D: np.ndarray, omega: np.ndarray, pi: np.ndarray, tiers: np.ndarray,
             mode: str = "adaptive", target: np.ndarray = None):
        """D: [|C|, d] contributor deltas; omega, pi, tiers: per contributor.
        mode 'oracle' (diagnostic only) uses the realised conditional target
        `target` to pick the hindsight lambda in [0, 1] minimising
        ||A(lambda) - target||^2. Returns the applied update (or None if |C| = 0)."""
        C = D.shape[0]
        if C == 0:
            if self.kalman and self.kf_init:
                self.P = self.P + self.Q
            self.last = {"C": 0}
            return None
        w3 = omega / omega.sum()
        wh = (omega / pi) / (omega / pi).sum()
        if C >= 2:
            self.sigma2 = self._ema(self.sigma2, self.pooled_dispersion(D))          # Kalman R (always pooled)
            if self.sigma_mode == "per_tier":
                st = self.tier_dispersion(D, tiers)
                if st is not None:                                                    # NOT updated otherwise
                    self.sigma2_tier = self._ema(self.sigma2_tier, st)
            s2l, fallback = self.sigma2_for_lambda()
            self.n_stat += 1
            self.n_fallback += int(fallback)
            diff = (wh - w3) @ D
            b_obs = max(float(diff @ diff) - s2l * float(np.sum((wh - w3) ** 2)), 0.0)
            self.b = self._ema(self.b, b_obs)
        if mode == "eq3":
            lam = 0.0
        elif mode == "hajek":
            lam = 1.0
        elif mode == "oracle":
            dvec = (wh - w3) @ D
            a3 = w3 @ D
            nn = float(dvec @ dvec)
            lam = float(np.clip((target - a3) @ dvec / nn, 0.0, 1.0)) if nn > 0 else 0.0
        else:
            lam = self.lam(w3, wh)
        wf = (1 - lam) * w3 + lam * wh
        A = wf @ D
        out = {"C": C, "lam": lam, "A": A}
        if not self.kalman:
            self.last = out
            return A
        if not self.kf_init:
            if self.sigma2 is not None:
                R = self.sigma2 * float(np.sum(wf * wf))
                self.x = A.copy()
                self.P = self.Q = self.Q_raw = R
                self.kf_init = True
                out.update(K=1.0, R=R)
            self.last = out
            return A
        R = self.sigma2 * float(np.sum(wf * wf))
        P_prev = self.P
        P_pred = P_prev + self.Q
        K = max(P_pred / (P_pred + R), self.kmin)
        innov = A - self.x
        self.x = self.x + K * innov
        self.P = (1 - K) * P_pred
        self.Q_raw = (1 - self.rho) * self.Q_raw + self.rho * (float(innov @ innov) - R - P_prev)
        self.Q = max(self.Q_raw, 1e-3 * R)
        nx = float(np.linalg.norm(self.x))
        clip = min(1.0, self.trust * float(np.linalg.norm(A)) / max(nx, 1e-12))
        out.update(K=K, R=R, clip=clip < 1.0)
        self.last = out
        return self.x * clip


# 11 -----------------------------------------------------------------------
def _bhat_sim(rng, draws, tier_means, client_sd, s2, pooled_or_tier):
    """Contributors: 4 / 3 / 1 per tier with pi 0.25 / 0.5 / 1, uniform omega.
    delta_i = m_tier + z_i + eps_i, z_i ~ client-specific mean (fixed), eps
    noise. b := ||sum d_i (m_tier(i) + z_i)||^2 (= ||E[AH]-E[A3]||^2 | C)."""
    C, d = 8, 32
    tiers = np.array([0] * 4 + [1] * 3 + [2])
    pi = np.array([0.25] * 4 + [0.5] * 3 + [1.0])
    om = np.full(C, 1.0 / C)
    w3 = om / om.sum()
    wh = (om / pi) / (om / pi).sum()
    dw = wh - w3
    z = rng.normal(size=(C, d)) * client_sd
    m = tier_means[tiers] + z
    b_true = float(np.sum((dw @ m) ** 2))
    eps = rng.normal(size=(draws, C, d)) * np.sqrt(s2 / d)
    D = m[None] + eps
    diff = np.einsum("i,nid->nd", dw, D)
    if pooled_or_tier == "pooled":
        s2h = np.sum((D - D.mean(1, keepdims=True)) ** 2, axis=(1, 2)) / (C - 1)
    else:
        ss = np.zeros(draws)
        for t in range(3):
            Dt = D[:, tiers == t]
            ss += np.sum((Dt - Dt.mean(1, keepdims=True)) ** 2, axis=(1, 2))
        s2h = ss / (C - 3)
    raw = np.sum(diff ** 2, 1) - s2h * np.sum(dw ** 2)
    noise_term = s2 * np.sum(dw ** 2)
    return b_true, raw.mean(), np.maximum(raw, 0).mean(), noise_term


def check_bhat_het(seed: int, quick: bool) -> Result:
    rng = gen(seed, 11)
    draws = 40000 if quick else 200000
    d, s2 = 32, 2.0
    zero = np.zeros((3, d))
    tm = rng.normal(size=(3, d)) * 0.15
    rows = {}
    # homogeneous means: b = 0, so the error is reported relative to the noise term it corrects
    b0, raw0, clip0, nt = _bhat_sim(gen(seed, 111), draws, zero, 0.0, s2, "pooled")
    rows["homog"] = (raw0 - b0) / nt
    for sm in ("pooled", "per_tier"):
        bt, raw, clp, _ = _bhat_sim(gen(seed, 112), draws, tm, 0.0, s2, sm)
        rows[("tier", sm)] = ((raw - bt) / bt, (clp - bt) / bt)
        bt2, raw2, clp2, _ = _bhat_sim(gen(seed, 113), draws, tm, 0.05, s2, sm)
        rows[("tier+client", sm)] = ((raw2 - bt2) / bt2, (clp2 - bt2) / bt2)
    ok = abs(rows["homog"]) < 0.02 and rows[("tier", "pooled")][0] < 0
    det = (f"homogeneous means (b = 0): |E[raw b_hat]| / (sigma2 sum d^2) = {abs(rows['homog']):.4f} (< 0.02; "
           f"after max(.,0) the clip adds +{clip0/nt:.3f} of the noise term). Heterogeneous, rel. bias raw / clipped: "
           f"tier means pooled {rows[('tier','pooled')][0]:+.3f} / {rows[('tier','pooled')][1]:+.3f}, "
           f"per_tier {rows[('tier','per_tier')][0]:+.3f} / {rows[('tier','per_tier')][1]:+.3f}; "
           f"tier+client means pooled {rows[('tier+client','pooled')][0]:+.3f} / {rows[('tier+client','pooled')][1]:+.3f}, "
           f"per_tier {rows[('tier+client','per_tier')][0]:+.3f} / {rows[('tier+client','per_tier')][1]:+.3f} "
           f"[conservative, empirical]")
    return Result("11", "b_hat under heterogeneity (pooled vs per_tier)", bool(ok), det, extra={"rows": rows})


# 12 -----------------------------------------------------------------------
def kalman_rule_run(Qt, R, steps, d, rng, rule, burn=1000):
    T = np.zeros(d)
    x = None
    P = Q = Q_raw = None
    errs = np.empty(steps - burn)
    qs = np.empty(steps - burn)
    for t in range(steps):
        T = T + rng.normal(size=d) * np.sqrt(Qt / d)
        A = T + rng.normal(size=d) * np.sqrt(R / d)
        if rule == "old":
            if x is None:
                x, P, Q = np.zeros(d), 1.0, 1.0
            P_prev = P
            P_pred = P + Q
            K = P_pred / (P_pred + R)
            innov = A - x
            x = x + K * innov
            P = (1 - K) * P_pred
            Q = 0.95 * Q + 0.05 * max(float(innov @ innov) - R, 1e-3)
        else:
            if x is None:            # first observation: pass-through, init from R
                x, P, Q, Q_raw = A.copy(), R, R, R
            else:
                P_prev = P
                P_pred = P_prev + Q
                K = P_pred / (P_pred + R)
                innov = A - x
                x = x + K * innov
                P = (1 - K) * P_pred
                Q_raw = 0.95 * Q_raw + 0.05 * (float(innov @ innov) - R - P_prev)
                Q = max(Q_raw, 1e-3 * R)
        if t >= burn:
            errs[t - burn] = float(np.sum((x - T) ** 2))
            qs[t - burn] = Q
    return float(errs.mean()), float(qs.mean())   # Q_hat = time average after burn-in


def check_adaptive_q(seed: int, quick: bool) -> Result:
    steps = 10000 if quick else 40000
    rows, ok = [], True
    table = {}
    for d in (16, 1):
        for k, (Qt, R) in enumerate(((0.05, 4.0), (0.5, 4.0), (2.0, 1.0))):
            Pp = (Qt + np.sqrt(Qt * Qt + 4 * Qt * R)) / 2
            Pf = Pp * R / (Pp + R)
            mo, qo = kalman_rule_run(Qt, R, steps, d, gen(seed, 1200 + 10 * d + k), "old")
            mn, qn = kalman_rule_run(Qt, R, steps, d, gen(seed, 1200 + 10 * d + k), "new")
            eo, en = mo / Pf - 1, mn / Pf - 1
            table[(d, Qt, R)] = (eo, en, qo, qn)
            ok &= (en <= eo + 0.02) and (en <= 0.60)          # rev. 8 criterion
            rows.append(f"d={d} (Q={Qt},R={R}): old {100*eo:+.1f}% -> new {100*en:+.1f}%, mean Q_hat old {qo:.3f} new {qn:.3f}")
    return Result("12", "adaptive Q: new rule vs old rule", bool(ok),
                  f"{steps} steps, K_min=0, same noise for both rules; rev. 8 criterion (new excess <= old excess + 2 pp, and new <= +60%) at d=16 and d=1: " + "; ".join(rows),
                  extra={"table": table})


# 13 -----------------------------------------------------------------------
def _scale_pipeline(scale: float, guard: str, seed: int, rounds: int = 25):
    """PRISM allocation (A-C) + adaptive blend (D) + Kalman (E) on synthetic
    deltas multiplied by `scale`. Returns per-round pi, lambda, K, updates."""
    rng_data = gen(seed, 1301)
    N, s, l, d = 30, 8, 8, 24
    budgets = np.array([2] * 18 + [4] * 9 + [8] * 3)        # RoC 6:3:1 of 8 layers
    tiers_all = np.array([0] * 18 + [1] * 9 + [2] * 3)
    lr, K_steps = 0.05, 5
    layer_scale = rng_data.lognormal(0, 0.7, size=l)
    tier_mean = rng_data.normal(size=(3, l, d)) * 0.3
    sched = [np.sort(rng_data.choice(N, s, replace=False)) for _ in range(rounds)]
    noise = [rng_data.normal(size=(s, l, d)) for _ in range(rounds)]
    alloc_rng = gen(seed, 1302)          # FedPRISM generator: same seed in both runs
    sEMA = np.full(l, np.nan)
    states = [LayerState(guard=guard) for _ in range(l)]
    rec = {"pi": [], "lam": [], "K": [], "upd": []}
    for t in range(rounds):
        S = sched[t]
        obs = ~np.isnan(sEMA)
        sc = np.where(obs, sEMA, np.median(sEMA[obs]) if obs.any() else 1.0)
        sc = np.sqrt(sc)
        m = np.zeros((s, l))
        pis = np.zeros((s, l))
        for a, i in enumerate(S):
            pis[a] = water_fill(sc, float(budgets[i]), 0.05)
            if budgets[i] < l:
                m[a, systematic_pps(pis[a], int(budgets[i]), alloc_rng)] = 1.0
            else:
                m[a] = 1.0
        delta = scale * layer_scale[None, :, None] * (tier_mean[tiers_all[S]] + noise[t])
        u2 = (np.sum(delta ** 2, -1) / (lr * K_steps) ** 2)            # u_ij^2
        omega = np.full(s, 1.0 / s)
        lam_t, K_t, upd_t = np.full(l, np.nan), np.full(l, np.nan), np.zeros((l, d))
        for j in range(l):
            Cj = m[:, j] == 1
            if Cj.any():
                mu2 = u2[Cj, j].mean()
                sEMA[j] = mu2 if np.isnan(sEMA[j]) else 0.9 * sEMA[j] + 0.1 * mu2
            u = states[j].step(delta[Cj, j], omega[Cj], pis[Cj, j], tiers_all[S][Cj])
            if u is not None:
                upd_t[j] = u
                lam_t[j] = states[j].last.get("lam", np.nan)
                K_t[j] = states[j].last.get("K", np.nan)
        rec["pi"].append(pis)
        rec["lam"].append(lam_t)
        rec["K"].append(K_t)
        rec["upd"].append(upd_t)
    return {k: np.array(v) for k, v in rec.items()}


def _rel(a, b, floor=0.0):
    """max |a-b| / max(|a|,|b|,floor) over entries; NaN equal only to NaN.
    floor = 1 is used for the dimensionless quantities in [0, 1] (pi, lambda,
    K): relative near 1, absolute near 0, where a mathematically exact 0
    (e.g. lambda* numerator under uniform weights) carries 1e-16 rounding."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    if np.any(np.isnan(a) ^ np.isnan(b)):
        return np.inf
    a, b = np.where(both_nan, 0.0, a), np.where(both_nan, 0.0, b)
    den = np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    r = np.where(den > 0, np.abs(a - b) / np.where(den > 0, den, 1.0), 0.0)
    return float(r.max())


def check_scale(seed: int, quick: bool) -> Result:
    out = {}
    for guard in ("fixed", "relative"):
        r1 = _scale_pipeline(1.0, guard, seed)
        r2 = _scale_pipeline(1e-3, guard, seed)
        nz = r1["upd"] != 0
        upd_err = float(np.max(np.abs(r2["upd"][nz] / 1e-3 - r1["upd"][nz]) / np.abs(r1["upd"][nz])))
        out[guard] = (_rel(r1["pi"], r2["pi"], 1.0), _rel(r1["lam"], r2["lam"], 1.0), _rel(r1["K"], r2["K"], 1.0), upd_err,
                      float(np.nanmean(r1["lam"])))
    ok_rel = all(v <= 1e-9 for v in out["relative"][:4])
    ok_fixed = all(v <= 1e-9 for v in out["fixed"][:4])
    det = "; ".join(f"{g} guard: max rel. diff pi {v[0]:.1e}, lambda {v[1]:.1e}, K {v[2]:.1e}, update/1e-3 {v[3]:.1e}"
                    for g, v in out.items())
    det += f". rev. 8 relative guard (pass criterion) {'passes' if ok_rel else 'FAILS'}; " \
           f"rev. 7 fixed +1e-12 (for reference) {'passes' if ok_fixed else 'fails'}"
    return Result("13", "scale invariance (x1e-3) of the full pipeline", ok_rel, det,
                  extra={"fixed_pass": ok_fixed, "out": out})


# 14 -----------------------------------------------------------------------
CL_ARMS = {                       # name -> (aggregation mode, Kalman on, --prism_sigma, pinned)
    "eq3": ("eq3", False, "per_tier"),                    # debias off, Kalman off
    "adaptive": ("adaptive", False, "per_tier"),          # debias on,  Kalman off (rev. 10 default)
    "eq3+kalman": ("eq3", True, "per_tier"),              # debias off, Kalman on (R always pooled)
    "adaptive+kalman": ("adaptive", True, "per_tier"),    # debias on,  Kalman on (rev. 10 default)
    "hajek": ("hajek", False, "per_tier"),                # reference only
    "adaptive_pooled": ("adaptive", False, "pooled"),     # --prism_sigma pooled (ablation)
    "adaptive_pooled+kalman": ("adaptive", True, "pooled"),
    "oracle": ("oracle", False, "per_tier"),              # diagnostic only (check 15)
    "oracle+kalman": ("oracle", True, "per_tier"),
}
_CL_CACHE: Dict[tuple, tuple] = {}
TIER_KAPPA = np.array([1.0, 0.5, 0.0])       # tier-correlated variant: offset scale for budgets 3 / 6 / 12


def closed_loop(seed: int, shift: float, arm: str, variant: str = "tier_random", rounds: int = 300):
    key = (seed, shift, arm, variant, rounds)
    if key not in _CL_CACHE:
        _CL_CACHE[key] = _closed_loop(seed, shift, arm, variant, rounds)
    return _CL_CACHE[key][0]


def closed_loop_lambda(seed: int, shift: float, arm: str, variant: str = "tier_random", rounds: int = 300):
    closed_loop(seed, shift, arm, variant, rounds)
    return _CL_CACHE[(seed, shift, arm, variant, rounds)][1]


def closed_loop_fallback(seed: int, shift: float, arm: str, variant: str = "tier_random", rounds: int = 300):
    closed_loop(seed, shift, arm, variant, rounds)
    return _CL_CACHE[(seed, shift, arm, variant, rounds)][2]


def _closed_loop(seed: int, shift: float, arm: str, variant: str, rounds: int):
    """FROZEN closed-loop quadratic test (CP-7; every parameter is listed in
    docs/MATH_VERIFICATION.md §1.14).
    N = 100 clients, l = 12 layers, d = 20, s = 10 per round (uniform without
    replacement), RoC 6:3:1 = 60/30/10 clients with budgets 3/6/12 layers.
    Allocation: np.random.choice(12, c, replace=False, p=q) for ALL N clients
    each round (as in Fed-HeLLo), q = linspace(0.5, 1.5, 12) / sum; exact pi by
    the bitmask DP. Allocation and schedule use np.random.RandomState(seed);
    problem and SGD noise use default_rng([seed, 7919, 1400]).
    Client loss f_i = 0.5 ||theta - theta*_i||^2 per layer; theta*_i =
    base + offset_i + z_i, base ~ N(0, 3^2), z_i ~ N(0, 1) (fixed per client).
      variant 'tier_random': offset_i = shift * v_tier(i), v_tier ~ N(0, 1)
                             independently per tier (independent of budget)
      variant 'tier_corr'  : offset_i = shift * kappa_tier(i) * v, one common
                             direction v ~ N(0, 1), kappa = 1.0 / 0.5 / 0.0 for
                             budgets 3 / 6 / 12 (low budget shifted further)
    theta_0 = 0. Local training: 5 SGD steps, lr 0.3, gradient (theta - theta*_i)
    + N(0, 1) noise, on the client's allocated layers only. Server: uniform
    omega, per-layer aggregation per arm (CL_ARMS), K_min 0.2, trust 2,
    rho 0.05, beta_agg 0.9, relative lambda* guard (rev. 8), pooled sigma2.
    The loss is separable across layers, so A1 holds exactly: a client's
    delta on a trained layer equals its full (all-layers) delta. The realised
    conditional target T_j = mean over S_t of the full deltas is therefore
    available, and is used only by the diagnostic 'oracle' arms.
    Returns (squared distance to the uniform-target optimum after each round,
    mean lambda over layer-rounds with |C_j| >= 2, fraction of those layer-rounds
    in which b_hat / lambda* fell back to the pooled EMA)."""
    N, l, d, s = 100, 12, 20, 10
    rs = np.random.RandomState(seed)
    g = gen(seed, 1400)
    tiers = np.array([0] * 60 + [1] * 30 + [2] * 10)
    budgets = np.array([3, 6, 12])[tiers]
    q = np.linspace(0.5, 1.5, l)
    q = q / q.sum()
    pi_tier = np.stack([successive_sampling_pi(q, c) if c < l else np.ones(l) for c in (3, 6, 12)])
    base = g.normal(size=(l, d)) * 3.0
    v = g.normal(size=(3, l, d))
    z = g.normal(size=(N, l, d))
    if variant == "tier_random":
        offset = shift * v[tiers]
    elif variant == "tier_corr":
        offset = shift * TIER_KAPPA[tiers][:, None, None] * v[0][None]
    else:
        raise ValueError(variant)
    opt_i = base[None] + offset + z
    opt = opt_i.mean(0)
    theta = np.zeros((l, d))
    mode, kal, smode = CL_ARMS[arm]
    states = [LayerState(kalman=kal, guard="relative", sigma_mode=smode) for _ in range(l)]
    dist = np.empty(rounds)
    lam_sum, lam_n = 0.0, 0
    for t in range(rounds):
        alloc = np.zeros((N, l))
        for i in range(N):
            c = budgets[i]
            alloc[i, rs.choice(l, size=c, replace=False, p=q) if c < l else np.arange(l)] = 1.0
        S = rs.choice(N, s, replace=False)
        local = np.repeat(theta[None], s, 0)
        for _ in range(5):                                # all layers: separable loss, so the trained
            grad = (local - opt_i[S]) + g.normal(size=(s, l, d))   # layers' deltas are unchanged
            local = local - 0.3 * grad
        delta = local - theta[None]                       # full deltas; only contributors are used below
        om = np.full(s, 1.0 / s)
        pis = pi_tier[tiers[S]]
        for j in range(l):
            Cj = alloc[S, j] == 1
            T_j = om @ delta[:, j]
            u = states[j].step(delta[Cj, j], om[Cj], pis[Cj, j], tiers[S][Cj], mode=mode, target=T_j)
            if u is not None:
                theta[j] += u
                if Cj.sum() >= 2:
                    lam_sum += states[j].last["lam"]
                    lam_n += 1
        dist[t] = float(np.sum((theta - opt) ** 2))
    n_stat = sum(st.n_stat for st in states)
    n_fb = sum(st.n_fallback for st in states)
    return dist, lam_sum / max(lam_n, 1), n_fb / max(n_stat, 1)


CL_MAIN = ("eq3", "adaptive", "eq3+kalman", "adaptive+kalman", "hajek", "adaptive_pooled", "adaptive_pooled+kalman")


def check_closed_loop(seed: int, quick: bool) -> Result:
    """CP-7 closed loop, --prism_sigma pinned per arm (rev. 10.1): the 2x2 and
    the thresholds use the default per_tier; pooled rows are reported for
    reference (the revision-8 reference values were pooled)."""
    seeds = [seed + k for k in range(2 if quick else 5)]
    res, stable, fb = {}, True, {}
    for variant in ("tier_random", "tier_corr"):
        for shift in (0.0, 1.0):
            if variant == "tier_corr" and shift == 0.0:
                continue                              # identical to tier_random at shift 0 by construction
            for arm in CL_MAIN:
                vals, fbs = [], []
                for sd in seeds:
                    dist = closed_loop(sd, shift, arm, variant)
                    if not np.all(np.isfinite(dist)) or dist[10:].max() > 10 * dist[9]:
                        stable = False
                    vals.append(dist[-50:].mean())
                    fbs.append(closed_loop_fallback(sd, shift, arm, variant))
                res[(variant, shift, arm)] = (float(np.mean(vals)), float(np.std(vals)))
                fb[(variant, shift, arm)] = float(np.mean(fbs))
    for arm in CL_MAIN:
        res[("tier_corr", 0.0, arm)] = res[("tier_random", 0.0, arm)]
        fb[("tier_corr", 0.0, arm)] = fb[("tier_random", 0.0, arm)]
    keys = [(v, sh) for v in ("tier_random", "tier_corr") for sh in (0.0, 1.0)]
    gain = {k: 1 - res[k + ("adaptive+kalman",)][0] / res[k + ("eq3",)][0] for k in keys}
    gain_p = {k: 1 - res[k + ("adaptive_pooled+kalman",)][0] / res[k + ("eq3",)][0] for k in keys}
    g0, g1 = gain[("tier_random", 0.0)], gain[("tier_random", 1.0)]
    ok = stable and g0 >= 0.15 and g1 >= 0.30
    fbmax = max(fb[k + ("adaptive+kalman",)] for k in keys)
    det = (f"CP-7 thresholds, --prism_sigma per_tier (default), tier_random: gain of adaptive+kalman over eq3 "
           f"{100*g0:.1f}% at shift 0 (>= 15%), {100*g1:.1f}% at shift 1 (>= 30%); "
           f"tier_corr (no threshold): {100*gain[('tier_corr', 1.0)]:.1f}% at shift 1; "
           f"--prism_sigma pooled (ablation): {100*gain_p[('tier_random', 0.0)]:.1f}% / {100*gain_p[('tier_random', 1.0)]:.1f}% "
           f"(tier_random), {100*gain_p[('tier_corr', 1.0)]:.1f}% (tier_corr shift 1); "
           f"max fraction of per_tier fallback layer-rounds {fbmax:.3f}; "
           f"stability (finite, <= 10x round-10) {'OK' if stable else 'VIOLATED'}. "
           f"Metric: squared distance to optimum, mean of the last 50 of 300 rounds, mean±sd over seeds {seeds}")
    return Result("14", "closed-loop quadratic (frozen CP-7 setup) + 2x2", bool(ok), det,
                  extra={"res": res, "gain": gain, "gain_p": gain_p, "fb": fb, "seeds": seeds})


# 15 -----------------------------------------------------------------------
DIAG_ROWS = (("eq3", "eq3+kalman"), ("adaptive_pooled", "adaptive_pooled+kalman"),
             ("adaptive", "adaptive+kalman"), ("oracle", "oracle+kalman"))


def check_oracle_diag(seed: int, quick: bool) -> Result:
    """Diagnostic (rev. 8): why is the debiasing gain small? On the frozen
    closed loop at shift 1 (both variants), compare Eq. 3, adaptive with
    pooled sigma2, adaptive with --prism_sigma per_tier, and adaptive with a
    hindsight oracle lambda (per layer and round, argmin over [0, 1] of
    ||A(lambda) - T_j||^2 against the realised conditional target). Reports
    distance and mean lambda. No pass threshold: PASS means every run
    finished with finite values."""
    seeds = [seed + k for k in range(2 if quick else 5)]
    res, finite = {}, True
    for variant in ("tier_random", "tier_corr"):
        for row in DIAG_ROWS:
            for arm in row:
                dv, lv = [], []
                for sd in seeds:
                    dist = closed_loop(sd, 1.0, arm, variant)
                    finite &= bool(np.all(np.isfinite(dist)))
                    dv.append(dist[-50:].mean())
                    lv.append(closed_loop_lambda(sd, 1.0, arm, variant))
                res[(variant, arm)] = (float(np.mean(dv)), float(np.std(dv)), float(np.mean(lv)))
    gains = {}
    for variant in ("tier_random", "tier_corr"):
        for k in (0, 1):
            e = res[(variant, DIAG_ROWS[0][k])][0]
            gains[(variant, k)] = {row[k]: 1 - res[(variant, row[k])][0] / e for row in DIAG_ROWS[1:]}
    det = "; ".join(
        f"{v} Kalman {'on' if k else 'off'}: " + ", ".join(f"{a} {100*g:+.1f}%" for a, g in gains[(v, k)].items())
        for v in ("tier_random", "tier_corr") for k in (0, 1))
    return Result("15", "diagnostic: oracle-lambda and per_tier (shift 1)", finite,
                  "distance reduction vs Eq. 3 (same Kalman setting): " + det +
                  f". Diagnostic only, no threshold; seeds {seeds}",
                  extra={"res": res, "seeds": seeds})


def print_oracle_table(r: Result) -> None:
    res = r.extra["res"]
    print("\nCheck 15: oracle-lambda / per_tier diagnostic, shift 1. Squared distance to optimum "
          f"(mean of last 50 of 300 rounds; mean ± sd over seeds {r.extra['seeds']}); mean lambda over "
          "layer-rounds with |C_j| >= 2")
    for variant in ("tier_random", "tier_corr"):
        print(f"\n  variant {variant}")
        print(f"  {'arm':<26}{'Kalman off':>16}{'lam':>7}{'Kalman on':>16}{'lam':>7}")
        names = ("Eq. 3", "adaptive (pooled)", "adaptive (per_tier)", "adaptive (oracle lambda)")
        for nm, (a0, a1) in zip(names, DIAG_ROWS):
            m0, s0, l0 = res[(variant, a0)]
            m1, s1, l1 = res[(variant, a1)]
            print(f"  {nm:<26}{m0:>9.1f} ± {s0:<4.1f}{l0:>7.3f}{m1:>9.1f} ± {s1:<4.1f}{l1:>7.3f}")


def print_closed_loop_tables(r: Result) -> None:
    res = r.extra["res"]
    print("\nCheck 14: 2x2 {debias off/on} x {Kalman off/on}, squared distance to optimum "
          f"(mean of last 50 of 300 rounds; mean ± sd over seeds {r.extra['seeds']})")
    for variant in ("tier_random", "tier_corr"):
        for shift in (0.0, 1.0):
            k = (variant, shift)
            note = "  (identical to tier_random: no offsets at shift 0)" if variant == "tier_corr" and shift == 0 else ""
            print(f"\n  variant {variant}, shift {int(shift)}{note}")
            print(f"  {'':<14}{'Kalman off':>16}{'Kalman on':>16}")
            for lab, a_off, a_on in (("debias off", "eq3", "eq3+kalman"), ("debias per_tier", "adaptive", "adaptive+kalman")):
                m0, s0 = res[k + (a_off,)]
                m1, s1 = res[k + (a_on,)]
                print(f"  {lab:<14}{m0:>9.1f} ± {s0:<4.1f}{m1:>9.1f} ± {s1:<4.1f}")
            mp0, sp0 = res[k + ("adaptive_pooled",)]
            mp1, sp1 = res[k + ("adaptive_pooled+kalman",)]
            print(f"  {'debias pooled':<14}{mp0:>9.1f} ± {sp0:<4.1f}{mp1:>9.1f} ± {sp1:<4.1f}  (--prism_sigma pooled, ablation)")
            mh, sh = res[k + ("hajek",)]
            print(f"  hajek (ref.)  {mh:>9.1f} ± {sh:<4.1f}   gain A+K vs eq3: {100*r.extra['gain'][k]:.1f}% (per_tier), "
                  f"{100*r.extra['gain_p'][k]:.1f}% (pooled); per_tier fallback fraction {r.extra['fb'][k + ('adaptive+kalman',)]:.3f}")


CHECKS: List[Callable[[int, bool], Result]] = [
    check_ht, check_lambda, check_bhat, check_dispersion, check_waterfill,
    check_pps, check_numpy_choice, check_kalman, check_old_vs_new, check_factor,
    check_bhat_het, check_adaptive_q, check_scale, check_closed_loop, check_oracle_diag,
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="fewer draws (smoke test)")
    a = ap.parse_args()
    t_all = time.perf_counter()
    results = []
    for fn in CHECKS:
        t0 = time.perf_counter()
        r = fn(a.seed, a.quick)
        r.seconds = time.perf_counter() - t0
        results.append(r)
        print(f"[{'PASS' if r.passed else 'FAIL'}] {r.cid:>2} {r.name} ({r.seconds:.1f}s)\n      {r.detail}", flush=True)
    for r in results:
        if r.cid == "14":
            print_closed_loop_tables(r)
        if r.cid == "15":
            print_oracle_table(r)
    for r in results:
        if r.cid == "10":
            print("\nCheck 10(d) per-tier mean weight x s (uniform target = 1.000):")
            print(f"{'s':>4} {'tier r':>6} {'E[w3]*s':>9} {'E[wh]*s':>9}")
            for s, _, _, per, _ in r.extra["table_d"]:
                for t, (a3, ah) in per.items():
                    print(f"{s:>4} {t:>6} {a3:>9.3f} {ah:>9.3f}")
    print("\n" + "=" * 60)
    print(f"{'#':>3}  {'check':<52} result")
    for r in results:
        print(f"{r.cid:>3}  {r.name:<52} {'PASS' if r.passed else 'FAIL'}")
    total = time.perf_counter() - t_all
    print(f"total time {total:.1f}s, seed {a.seed}, quick={a.quick}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
