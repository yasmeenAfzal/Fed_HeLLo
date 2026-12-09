"""CP-5: tests of utils/prism.py.

Part 1 re-runs the CP-M numerical checks (analysis/verify_math.py, docs/MATH_VERIFICATION.md) against the
utils/prism.py functions, with fewer Monte Carlo draws so the file runs on the login node in about a minute.
Part 2 checks equivalence with the CP-M reference implementation on random inputs.
Part 3 covers the edge cases listed in CP-5.
CPU only; no repository engine code is imported.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'analysis'))

import verify_math as ref  # noqa: E402  (CP-M reference, independent of utils/prism.py)
from utils import prism as P  # noqa: E402


def G(cid, seed=0):
    return np.random.default_rng([seed, 7919, cid])


# =============================================================================== Part 1: CP-M checks

def test_ht_conditionally_unbiased():
    """CP-M check 1: E[AHT_j | S_t] = T_j with water-filled pi and systematic PPS."""
    rng = G(1)
    s, l, d, draws = 6, 6, 4, 20000
    budgets = np.array([2, 2, 2, 3, 3, 6])
    omega = np.full(s, 1.0 / s)
    delta = rng.lognormal(0, 0.6, l)[None, :, None] * (rng.normal(size=(1, l, d)) + 0.5 * rng.normal(size=(s, l, d)))
    T = np.einsum('i,ijd->jd', omega, delta)
    scores = np.sqrt(np.mean(np.sum(delta ** 2, -1), 0))
    pis = np.stack([P.water_fill(scores, float(c), 0.05) for c in budgets])
    acc = np.zeros((l, d))
    for _ in range(draws):
        for i, c in enumerate(budgets):
            sel = P.systematic_pps(pis[i], int(c), rng)
            acc[sel] += omega[i] * delta[i, sel] / pis[i, sel][:, None]
    var = np.einsum('i,ij->j', omega ** 2, np.sum(delta ** 2, -1) * (1 - pis) / pis)
    err = np.linalg.norm(acc / draws - T, axis=1)
    assert np.all(err <= 5 * np.sqrt(var / draws) + 1e-9 * np.linalg.norm(T, axis=1)), (err, np.sqrt(var / draws))


def test_lambda_star_minimises_blend_mse():
    """CP-M check 2: lambda* is the minimiser of the convex MSE(lambda) on [0, 1]."""
    rng = G(2)
    grid = np.linspace(0, 1, 20001)
    for _ in range(300):
        C = rng.integers(2, 8)
        w3 = rng.random(C); w3 /= w3.sum()
        wh = rng.random(C); wh /= wh.sum()
        b, s2 = rng.lognormal(0, 2), rng.lognormal(0, 2)
        lam = P.lambda_star(b, s2, w3, wh)
        best = grid[np.argmin(ref.blend_mse(grid, b, s2, w3, wh))]
        assert ref.blend_mse(lam, b, s2, w3, wh) <= ref.blend_mse(best, b, s2, w3, wh) + 1e-9 * (b + s2)


def test_bias_observation_unbiased():
    """CP-M check 3: E[bias_observation(true sigma2)] + clipping mass ~ b under the A3 model."""
    rng = G(3)
    C, d, draws = 5, 30, 4000
    pi = np.array([0.3, 0.3, 0.6, 0.6, 1.0])
    w3, wh = P.blend_weights(np.ones(C), pi)
    mu_shift = rng.normal(size=(C, d)) * 0.4          # client means differ -> A3 biased
    s2 = 2.0
    b_true = float(np.sum(((wh - w3) @ mu_shift) ** 2))
    raw = []
    for _ in range(draws):
        D = torch.from_numpy(mu_shift + rng.normal(size=(C, d)) * np.sqrt(s2 / d))
        diff = torch.from_numpy(wh - w3) @ D
        raw.append(float(diff @ diff) - s2 * float(np.sum((wh - w3) ** 2)))
        assert P.bias_observation(D, w3, wh, s2) == max(raw[-1], 0.0)
    assert abs(np.mean(raw) - b_true) < 4 * np.std(raw) / np.sqrt(draws)


def test_dispersion_unbiased():
    """CP-M check 4: pooled and per-tier dispersions are unbiased for sigma2 under A3."""
    rng = G(4)
    C, d, s2, draws = 6, 10, 3.0, 4000
    tiers = np.array([0, 0, 0, 1, 1, 2])
    tier_mean = rng.normal(size=(3, d))
    pooled, tier = [], []
    for _ in range(draws):
        E = rng.normal(size=(C, d)) * np.sqrt(s2 / d)
        pooled.append(P.pooled_dispersion(torch.from_numpy(E)))
        tier.append(P.tier_dispersion(torch.from_numpy(tier_mean[tiers] + E), tiers))
    for v in (pooled, tier):
        assert abs(np.mean(v) - s2) < 4 * np.std(v) / np.sqrt(draws)


def test_water_fill_kkt():
    """CP-M check 5: the water-filling solution satisfies the KKT certificate, including huge ratios."""
    rng = G(5)
    for _ in range(400):
        l = int(rng.integers(3, 33))
        eps = 0.05
        c = float(rng.integers(int(np.ceil(l * eps)), l + 1))
        s = rng.lognormal(0, rng.choice([0.5, 3.0, 8.0]), l)
        pi = P.water_fill(s, c, eps)
        assert abs(pi.sum() - c) <= 1e-9
        assert np.all(pi >= eps - 1e-15) and np.all(pi <= 1 + 1e-15)
        if c < l:
            assert ref.kkt_certificate(s, pi, c, eps)


def test_systematic_pps_inclusion():
    """CP-M check 6: exactly c distinct units, empirical inclusion = pi."""
    rng = G(6)
    l, c, draws = 10, 4, 30000
    pi = P.water_fill(rng.lognormal(0, 1, l), float(c), 0.05)
    cnt = np.zeros(l)
    for _ in range(draws):
        sel = P.systematic_pps(pi, c, rng)
        assert sel.size == c and np.unique(sel).size == c
        cnt[sel] += 1
    se = np.sqrt(pi * (1 - pi) / draws) + 1e-12
    assert np.all(np.abs(cnt / draws - pi) <= 5 * se)


def test_successive_sampling_pi_matches_numpy_choice():
    """CP-M check 7: bitmask DP equals Monte Carlo of np.random.choice(replace=False, p=q)."""
    rs = np.random.RandomState(7)                     # private instance, global stream untouched
    q = np.linspace(0.5, 1.5, 12); q /= q.sum()
    for c in (3, 6):
        pi = P.successive_sampling_pi(q, c)
        assert abs(pi.sum() - c) < 1e-9
        draws = 20000
        cnt = np.zeros(12)
        for _ in range(draws):
            cnt[rs.choice(12, c, replace=False, p=q)] += 1
        assert np.max(np.abs(cnt / draws - pi)) < 0.01


def _kalman_mse(Qt, R, steps, d, rng, kmin=0.0, adaptive=False):
    T = np.zeros(d); x = None
    errs = []
    burn = steps // 5
    for t in range(steps):
        T = T + rng.normal(size=d) * np.sqrt(Qt / d)
        A = torch.from_numpy(T + rng.normal(size=d) * np.sqrt(R / d))
        if x is None:
            x, Pk, Q, Qr = A.clone(), R, (R if adaptive else Qt), (R if adaptive else Qt)
        else:
            _, x, Pk, Q, Qr, K, _ = P.kalman_update(x, Pk, Q, Qr, A, R, kmin, 0.05 if adaptive else 0.0, 1e9)
        if t >= burn:
            errs.append(float(((x.numpy() - T) ** 2).sum()))
    return float(np.mean(errs)), Q


def test_kalman_steady_state_riccati():
    """CP-M check 8: with the true Q and K_min = 0 the filter MSE equals the Riccati posterior P_f."""
    for k, (Qt, R) in enumerate(((0.1, 1.0), (1.0, 1.0), (0.01, 2.0))):
        mse, _ = _kalman_mse(Qt, R, 30000, 16, G(80 + k))
        Pp = (Qt + np.sqrt(Qt * Qt + 4 * Qt * R)) / 2
        Pf = Pp * R / (Pp + R)
        assert abs(mse - Pf) / Pf < 0.05, (Qt, R, mse, Pf)


def test_adaptive_q_matches_reference_rule():
    """CP-M check 12: kalman_update's adaptive Q rule is the reference 'new' rule, bit for bit in float64,
    and its excess MSE stays within the revision-8 bound (<= +60%)."""
    for d in (16, 1):
        for k, (Qt, R) in enumerate(((0.05, 4.0), (0.5, 4.0), (2.0, 1.0))):
            steps = 6000
            mref, qref = ref.kalman_rule_run(Qt, R, steps, d, G(1200 + 10 * d + k), 'new', burn=1000)
            rng = G(1200 + 10 * d + k)
            T = np.zeros(d); x = None; errs, qs = [], []
            for t in range(steps):
                T = T + rng.normal(size=d) * np.sqrt(Qt / d)
                A = torch.from_numpy(T + rng.normal(size=d) * np.sqrt(R / d))
                if x is None:
                    x, Pk, Q, Qr = A.clone(), R, R, R
                else:
                    _, x, Pk, Q, Qr, _, _ = P.kalman_update(x, Pk, Q, Qr, A, R, 0.0, 0.05, 1e9)
                if t >= 1000:
                    errs.append(float(((x.numpy() - T) ** 2).sum())); qs.append(Q)
            assert np.isclose(np.mean(errs), mref, rtol=1e-12) and np.isclose(np.mean(qs), qref, rtol=1e-12)
            Pp = (Qt + np.sqrt(Qt * Qt + 4 * Qt * R)) / 2
            assert np.mean(errs) / (Pp * R / (Pp + R)) - 1 <= 0.60


def _pipeline(scale, seed=0, rounds=25):
    """CP-M check 13 pipeline (A-E) on utils/prism.py; returns pi, lambda, K and updates per round."""
    rd = G(1301, seed)
    N, s, l, d = 30, 8, 8, 24
    budgets = np.array([2] * 18 + [4] * 9 + [8] * 3)
    tiers_all = np.array([0] * 18 + [1] * 9 + [2] * 3)
    lr, K_steps = 0.05, 5
    layer_scale = rd.lognormal(0, 0.7, size=l)
    tier_mean = rd.normal(size=(3, l, d)) * 0.3
    sched = [np.sort(rd.choice(N, s, replace=False)) for _ in range(rounds)]
    noise = [rd.normal(size=(s, l, d)) for _ in range(rounds)]
    alloc = G(1302, seed)
    score = P.ScoreEMA(l)
    st = [P.PrismLayerState() for _ in range(l)]
    rec = {'pi': [], 'lam': [], 'K': [], 'upd': []}
    for t in range(rounds):
        S = sched[t]
        sc = score.scores()
        m = np.zeros((s, l)); pis = np.zeros((s, l))
        for a, i in enumerate(S):
            pis[a], sel = P.allocate_client(sc, int(budgets[i]), 0.05, alloc)
            m[a, sel] = 1
        delta = scale * layer_scale[None, :, None] * (tier_mean[tiers_all[S]] + noise[t])
        om = np.full(s, 1.0 / s)
        lam_t, K_t, upd_t = np.full(l, np.nan), np.full(l, np.nan), np.zeros((l, d))
        for j in range(l):
            Cj = m[:, j] == 1
            if Cj.any():
                score.update(j, np.linalg.norm(delta[Cj, j], axis=1), [lr] * Cj.sum(), [K_steps] * Cj.sum())
            u = st[j].step(delta[Cj, j], om[Cj], pis[Cj, j], tiers_all[S][Cj])
            if u is not None:
                upd_t[j] = u.numpy()
                lam_t[j] = st[j].last.get('lam', np.nan)
                K_t[j] = st[j].last.get('K', np.nan)
        for k, v in (('pi', pis), ('lam', lam_t), ('K', K_t), ('upd', upd_t)):
            rec[k].append(v)
    return {k: np.array(v) for k, v in rec.items()}


def test_scale_invariance():
    """CP-M check 13: multiplying every delta by a constant leaves pi, lambda* and K unchanged and scales the
    update (relative guard, scale-free initialisation)."""
    base = _pipeline(1.0)
    for sc in (1e-6, 1e3):
        r = _pipeline(sc)
        assert ref._rel(r['pi'], base['pi'], 1) < 1e-6
        assert ref._rel(r['lam'], base['lam'], 1) < 1e-6
        assert ref._rel(r['K'], base['K'], 1) < 1e-6
        # Kalman x is stored in float32 (CP-7), so compare the update vectors by relative norm
        diff = np.linalg.norm((r['upd'] / sc - base['upd']).reshape(25, -1), axis=1)
        assert np.all(diff <= 1e-6 * np.linalg.norm(base['upd'].reshape(25, -1), axis=1) + 1e-300)


# =============================================================================== Part 2: reference equivalence

def test_water_fill_and_pps_equal_reference():
    rng = G(20)
    for _ in range(100):
        l = int(rng.integers(2, 20)); c = int(rng.integers(1, l + 1))
        s = rng.lognormal(0, 2, l)
        a, b = P.water_fill(s, float(c), 0.05), ref.water_fill(s, float(c), 0.05)
        assert np.array_equal(a, b)
        if c < l:
            seed = int(rng.integers(1 << 30))
            assert np.array_equal(P.systematic_pps(a, c, np.random.default_rng(seed)),
                                  ref.systematic_pps(b, c, np.random.default_rng(seed)))


@pytest.mark.parametrize('mode,kalman,smode', [('eq3', False, 'per_tier'), ('adaptive', False, 'per_tier'),
                                               ('adaptive', True, 'per_tier'), ('eq3', True, 'per_tier'),
                                               ('hajek', False, 'per_tier'), ('adaptive', True, 'pooled')])
def test_layer_state_equals_reference(mode, kalman, smode):
    """PrismLayerState reproduces the CP-M LayerState on a random 60-round sequence with |C| = 0, 1 and >= 2."""
    rng = G(21)
    d = 12
    ours = P.PrismLayerState(sigma_mode=smode, kalman=kalman)
    theirs = ref.LayerState(sigma_mode=smode, kalman=kalman)
    for t in range(60):
        C = int(rng.choice([0, 1, 2, 3, 5]))
        D = rng.normal(size=(C, d)) * rng.lognormal(0, 1) + rng.normal(size=d)
        om = np.full(C, 0.1)
        pi = rng.choice([0.25, 0.5, 1.0], size=C)
        tiers = rng.integers(0, 3, size=C)
        a = ours.step(D, om, pi, tiers, mode=mode)
        b = theirs.step(D, om, pi, tiers, mode=mode)
        assert (a is None) == (b is None)
        if a is not None:
            np.testing.assert_allclose(a.numpy(), b, rtol=1e-5, atol=1e-6 * (np.abs(b).max() + 1e-30))


# =============================================================================== Part 3: edge cases

def test_contributors_zero_and_one():
    st = P.PrismLayerState()
    assert st.step(np.zeros((0, 4)), [], [], [], mode='adaptive') is None
    D = np.array([[1.0, 2.0, 3.0, 4.0]])
    u = st.step(D, [0.1], [0.5], [0], mode='adaptive')
    np.testing.assert_allclose(u.numpy(), D[0])      # |C| = 1: A3 = AH = the delta; no stats; pass-through
    assert st.sigma2 is None and st.b is None and not st.kf_init


def test_full_budget_and_minimum_budget():
    s = np.array([1.0, 5.0, 0.1, 2.0])
    assert np.array_equal(P.water_fill(s, 4.0, 0.05), np.ones(4))          # c_i = l
    np.testing.assert_allclose(P.water_fill(s, 0.2, 0.05), np.full(4, 0.05))  # l * eps = c_i
    with pytest.raises(ValueError):
        P.water_fill(s, 0.1, 0.05)                                         # c < l * eps
    with pytest.raises(ValueError):
        P.water_fill(s, 5.0, 0.05)                                         # c > l


def test_scores_with_zeros_and_huge_ratios():
    s = np.array([0.0, 0.0, 1e-200, 1e200, 1.0, 0.0])
    pi = P.water_fill(s, 3.0, 0.05)
    assert abs(pi.sum() - 3.0) < 1e-9 and pi[0] == 0.05 and pi[3] == 1.0
    np.testing.assert_allclose(P.water_fill(np.zeros(6), 3.0, 0.05), np.full(6, 0.5))


def test_pi_rounding_drift():
    rng = np.random.default_rng(0)
    pi = np.full(7, 3.0 / 7.0) * (1 + 1e-9)          # sum = 3 + 3e-9
    assert P.systematic_pps(pi, 3, rng).size == 3
    with pytest.raises(ValueError):
        P.systematic_pps(np.full(7, 0.5), 3, rng)     # sum 3.5 != 3


def test_identical_deltas_sigma_zero():
    st = P.PrismLayerState()
    D = np.tile(np.array([0.5, -1.0, 2.0]), (4, 1))
    for _ in range(3):
        u = st.step(D, np.full(4, 0.25), [0.3, 0.3, 1.0, 1.0], [0, 0, 1, 1])
        assert torch.isfinite(u).all()
        np.testing.assert_allclose(u.numpy(), D[0], rtol=1e-6)
    assert st.sigma2 == 0.0 and 0.0 <= st.last['lam'] <= 1.0   # any lambda gives the same aggregate here


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_raises(bad):
    D = np.ones((3, 4)); D[1, 2] = bad
    with pytest.raises(ValueError):
        P.PrismLayerState().step(D, np.ones(3), np.ones(3), [0, 1, 2])
    with pytest.raises(ValueError):
        P.water_fill(np.array([1.0, bad, 2.0]), 2.0, 0.05)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_low_precision_is_upcast(dtype):
    rng = G(30)
    D32 = torch.from_numpy(rng.normal(size=(4, 8))).to(dtype)
    a = P.PrismLayerState(kalman=False).step(D32, np.full(4, 0.25), [0.5] * 4, [0, 0, 1, 1])
    b = P.PrismLayerState(kalman=False).step(D32.double(), np.full(4, 0.25), [0.5] * 4, [0, 0, 1, 1])
    assert a.dtype == torch.float64 and torch.equal(a, b)


def test_determinism_given_generator_seed():
    s = np.array([3.0, 1.0, 0.5, 2.0, 0.1, 1.5])
    r1 = [P.allocate_client(s, 3, 0.05, P.make_generator(0, t, 'allocation'))[1].tolist() for t in range(20)]
    r2 = [P.allocate_client(s, 3, 0.05, P.make_generator(0, t, 'allocation'))[1].tolist() for t in range(20)]
    assert r1 == r2
    assert r1 != [P.allocate_client(s, 3, 0.05, P.make_generator(1, t, 'allocation'))[1].tolist() for t in range(20)]


def test_no_global_rng_use():
    """The PRISM core must not consume any global random stream (§0.6)."""
    import random
    np.random.seed(123); torch.manual_seed(123); random.seed(123)
    st_np, st_t, st_py = np.random.get_state(), torch.get_rng_state(), random.getstate()
    _pipeline(1.0, rounds=5)
    assert np.array_equal(np.random.get_state()[1], st_np[1]) and np.random.get_state()[2] == st_np[2]
    assert torch.equal(torch.get_rng_state(), st_t) and random.getstate() == st_py


def test_score_ema_initialisation():
    sc = P.ScoreEMA(4)
    np.testing.assert_array_equal(sc.scores(), np.ones(4))                 # nothing observed: uniform
    sc.update(1, [2.0, 4.0], [0.1, 0.1], [2, 2])                           # u = 10, 20 -> mean u^2 = 250
    sc.update(3, [1.0], [0.5], [1])                                        # u = 2 -> 4
    np.testing.assert_allclose(sc.scores(), [np.median([np.sqrt(250), 2.0]), np.sqrt(250), np.median([np.sqrt(250), 2.0]), 2.0])
    sc.update(3, [3.0], [0.5], [1])                                        # u^2 = 36: EMA 0.9*4 + 0.1*36
    assert np.isclose(sc.scores()[3], np.sqrt(0.9 * 4 + 0.1 * 36)) and sc.n == [0, 1, 0, 2]
