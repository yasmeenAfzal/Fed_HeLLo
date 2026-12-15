"""V1 (docs/VALIDATION.md): Monte Carlo checks of the estimator maths, on the project's own functions (CPU).

  python scripts/validation/v1_estimators.py [--draws 100000] [--seed 0]

V1a inclusion probabilities: the engine's allocation path (water_fill + systematic_pps, one private generator per
    round shared by the selected clients, as ffm_prism does) for l = 12 layers, eps 0.05, per-client budgets c = 3, 6,
    9, 12 (our tiers 3 / 6 / 12 and 6 / 9 / 12), three score profiles and 10 or 5 (k5) clients per round. For every
    (budget, profile, k, layer): z = (freq - pi) / sqrt(pi (1 - pi) / N). Pass: every layer with pi = 1 is always
    selected, every draw has exactly c distinct layers, and the number of |z| > 3 is not above the 99% quantile of
    Binomial(checks, 0.0027) (what an exact sampler gives by chance), with max |z| < 4.5.
V1b HT / Hajek / lambda*: synthetic fixed client deltas, masks drawn with the real sampler. HT: per layer, Hotelling
    T^2 of the Monte Carlo mean of (HT - T) over the layer's d coordinates (they share the mask); pass if the number of
    layers with p < 0.0027 is within chance (Binomial 99% quantile) and min p > 1e-5. Hajek: its bias is reported; pass if it shrinks when the expected number of
    contributors grows (s 10 -> 40: bias ratio > 2). lambda*: lambda_star equals the minimiser of the closed-form MSE
    on a 1e-4 grid (|diff| <= 2e-4 or equal MSE within 1e-12 relative) on 2,000 random cases, and MSE(lambda*) <=
    min(MSE(0), MSE(1)).
V1c sigma^2: deltas = mu (+ tier offsets) + isotropic Gaussian noise with known sigma^2. The pooled and per-tier
    dispersions are unbiased for their targets (|mean/target - 1| <= 3 s.e.), and the EMA sigma^2 (beta 0.9) as used
    for R = sigma2 sum wf^2 gives a 95% chi-square region for ||A - mu||^2 whose coverage is in [0.93, 0.97].
Exit code 0 iff every check passes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom, chi2, f as fdist

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.prism import (allocate_client, blend_weights, ema, lambda_star, make_generator,  # noqa: E402
                         pooled_dispersion, systematic_pps, tier_dispersion, water_fill)


def v1a(draws, seed, out):
    l, eps = 12, 0.05
    rng = np.random.default_rng(seed)
    profiles = {'uniform': np.ones(l), 'skewed': np.linspace(0.2, 3.0, l),
                'gamma': np.sort(rng.gamma(0.7, 1.0, l))[::-1] + 1e-3}
    zs, ok = [], True
    for c in (3, 6, 9, 12):
        for name, s in profiles.items():
            for k in (10, 5):
                pi = water_fill(s, float(c), eps)
                rounds = draws // k
                cnt = np.zeros(l)
                zc = []
                for t in range(rounds):
                    gen = make_generator(seed, t, 'allocation')
                    for _ in range(k):
                        if t < 100:      # the engine's own call (allocate_client); pi is deterministic given s
                            p2, sel = allocate_client(s, c, eps, gen)
                            ok &= bool(np.array_equal(p2, pi))
                        else:            # same pi, same generator stream, without re-running the bisection
                            sel = systematic_pps(pi, c, gen)
                        if len(sel) != c or np.unique(sel).size != c:
                            ok = False
                        cnt[sel] += 1
                N = rounds * k
                f = cnt / N
                for j in range(l):
                    if pi[j] >= 1 - 1e-12:
                        ok &= bool(f[j] == 1.0)
                        continue
                    z = (f[j] - pi[j]) / np.sqrt(pi[j] * (1 - pi[j]) / N)
                    zs.append(z)
                    zc.append(abs(z))
                out(f'  V1a c={c:2d} {name:8s} k={k:2d}: N={N}, max |freq - pi| {np.max(np.abs(f - pi)):.4f}, '
                    + (f'max |z| {max(zc):.2f}' if zc else 'all pi = 1, always selected'))
    zs = np.abs(np.asarray(zs))
    m = zs.size
    lim = int(binom.ppf(0.99, m, 0.0027))
    n3 = int((zs > 3).sum())
    passed = ok and n3 <= lim and (zs.max() if m else 0) < 4.5
    out(f'V1a inclusion probabilities: {m} checks with pi < 1, {n3} outside 3 s.e. (chance allows <= {lim}), '
        f'max |z| {zs.max():.2f} -> {"PASS" if passed else "FAIL"}')
    return passed


def _mask_draws(pis, s_draws, gen, c_per_client):
    """Masks m[i, j] for one round: client i trains c_i layers drawn by systematic PPS with its pi_i."""
    return np.stack([np.isin(np.arange(pis.shape[1]), systematic_pps(pis[i], c_per_client[i], gen))
                     for i in range(pis.shape[0])])


def v1b(draws, seed, out):
    rng = np.random.default_rng(seed + 1)
    l, d = 12, 6
    res = True
    biases = {}
    for s in (10, 40):
        c = rng.choice([3, 6, 12], size=s, p=[0.6, 0.3, 0.1])
        scores = np.linspace(0.5, 2.0, l)
        pis = np.stack([water_fill(scores, float(ci), 0.05) for ci in c])
        delta = rng.standard_normal((s, l, d)) + 0.5 * (c[:, None, None] / 12.0)   # tier-dependent client means
        omega = np.full(s, 1.0 / s)
        T = np.einsum('i,ijd->jd', omega, delta)
        n = draws // (10 if s == 40 else 4)
        ht = np.zeros((n, l, d))
        hj = np.full((n, l, d), np.nan)
        gen = np.random.default_rng(seed + 2)
        for r in range(n):
            m = _mask_draws(pis, s, gen, c)
            w = omega[:, None] * m / pis                       # HT weights per (client, layer)
            ht[r] = np.einsum('ij,ijd->jd', w, delta)
            den = w.sum(0)
            okj = den > 0
            hj[r, okj] = np.einsum('ij,ijd->jd', w[:, okj], delta[:, okj]) / den[okj, None]
        # one test per layer on the d-vector (coordinates of a layer share the mask, so they are not independent):
        # Hotelling T^2 of the MC mean of HT - T, F(d, n - d) reference
        pv = []
        for j in range(l):
            X = ht[:, j, :] - T[j]
            mbar = X.mean(0)
            S = np.cov(X, rowvar=False)
            t2 = n * float(mbar @ np.linalg.solve(S, mbar))
            pv.append(float(fdist.sf(t2 * (n - d) / (d * (n - 1)), d, n - d)))
        pv = np.asarray(pv)
        n3 = int((pv < 0.0027).sum())
        lim = int(binom.ppf(0.99, l, 0.0027))
        ok_ht = n3 <= lim and pv.min() > 1e-5
        zmax = float(pv.min())
        m_tests = l
        hb = np.nanmean(hj, 0) - T
        biases[s] = float(np.sqrt((hb ** 2).sum(-1)).mean())
        out(f'  V1b s={s}: HT Hotelling per layer: min p {zmax:.4f} ({n3} of {m_tests} layers with p < 0.0027, chance allows <= {lim}) '
            f'-> {"PASS" if ok_ht else "FAIL"}; Hajek mean |bias| per layer {biases[s]:.4f} '
            f'(|T| per layer {float(np.sqrt((T ** 2).sum(-1)).mean()):.3f}, n = {n})')
        res &= ok_ht
    ratio = biases[10] / max(biases[40], 1e-12)
    ok_h = ratio > 2.0
    out(f'  V1b Hajek bias shrinks with more contributors: s 10 -> 40 ratio {ratio:.2f} -> {"PASS" if ok_h else "FAIL"}')
    res &= ok_h
    # lambda* closed form
    bad = 0
    grid = np.linspace(0, 1, 10001)
    for _ in range(2000):
        C = int(rng.integers(2, 12))
        w3 = rng.dirichlet(np.ones(C))
        wh = rng.dirichlet(np.ones(C) * rng.uniform(0.2, 5))
        b, s2 = float(rng.exponential(1.0) * rng.choice([0, 1e-3, 1, 100])), float(rng.exponential(1.0))
        mse = lambda lam: (1 - lam) ** 2 * b + s2 * np.sum(((1 - lam)[..., None] * w3 + lam[..., None] * wh) ** 2, -1)
        g = mse(grid)
        lam = lambda_star(b, s2, w3, wh)
        m_star = float(mse(np.array(lam)))
        if not (abs(lam - grid[np.argmin(g)]) <= 2e-4 or m_star <= g.min() * (1 + 1e-12) + 1e-15):
            bad += 1
        if m_star > min(g[0], g[-1]) * (1 + 1e-12) + 1e-15:
            bad += 1
    out(f'  V1b lambda* vs grid minimiser of MSE(lambda), 2000 cases: {bad} failures -> {"PASS" if bad == 0 else "FAIL"}')
    return res and bad == 0


def v1c(draws, seed, out):
    rng = np.random.default_rng(seed + 3)
    d, sigma2_true = 50, 4.0
    res = True
    for C, tiered in ((4, False), (8, False), (8, True)):
        n = max(2000, draws // 20)
        tiers = np.arange(C) % 3
        offs = (rng.standard_normal((3, d)) * 1.5) if tiered else np.zeros((3, d))
        pooled, per_tier = np.zeros(n), np.zeros(n)
        for r in range(n):
            D = offs[tiers] + rng.standard_normal((C, d)) * np.sqrt(sigma2_true / d)
            Dt = torch.from_numpy(D)
            pooled[r] = pooled_dispersion(Dt)
            per_tier[r] = tier_dispersion(Dt, tiers)
        target_pooled = sigma2_true + (np.sum((offs[tiers] - offs[tiers].mean(0)) ** 2) / (C - 1) if tiered else 0.0)
        for name, v, tgt in (('pooled', pooled, target_pooled), ('per_tier', per_tier, sigma2_true)):
            z = (v.mean() - tgt) / (v.std(ddof=1) / np.sqrt(n))
            ok = abs(z) <= 3
            res &= ok
            out(f'  V1c C={C} tiers={"yes" if tiered else "no "} {name:8s}: mean {v.mean():.4f} vs target {tgt:.4f} '
                f'(z {z:+.2f}) -> {"PASS" if ok else "FAIL"}')
    # coverage of the R used by the Kalman stage: EMA sigma2 (beta 0.9), A = wf . D with unequal weights
    C, n = 6, max(4000, draws // 10)
    mu = rng.standard_normal(d)
    s2 = None
    hit = tot = 0
    q = chi2.ppf(0.95, d)
    for r in range(n):
        D = mu + rng.standard_normal((C, d)) * np.sqrt(sigma2_true / d)
        s2 = ema(s2, pooled_dispersion(torch.from_numpy(D)), 0.9)
        w = rng.dirichlet(np.ones(C) * 2)
        A = w @ D
        if r >= 20:
            v = s2 * float(np.sum(w ** 2))
            hit += float(np.sum((A - mu) ** 2)) <= v / d * q
            tot += 1
    cov = hit / tot
    ok = 0.93 <= cov <= 0.97
    out(f'  V1c coverage of the 95% region from R = sigma2_EMA * sum wf^2: {cov:.4f} over {tot} rounds '
        f'-> {"PASS" if ok else "FAIL"}')
    return res and ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=100000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ok = all([v1a(a.draws, a.seed, print), v1b(a.draws, a.seed, print), v1c(a.draws, a.seed, print)])
    print(f'V1: {"PASS" if ok else "FAIL"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
