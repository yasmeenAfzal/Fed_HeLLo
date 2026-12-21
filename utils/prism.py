"""FedPRISM maths core (FEDPRISM_SPEC revision 11, PART 1 §1.3-§1.5 A-E).

Pure functions plus two small state classes. Every equation cites its spec section.

Rules this module keeps (spec §0.6, §0.3):
  - It never touches a global RNG (Python ``random``, ``np.random``, torch). Randomness comes only from an
    explicit ``np.random.Generator`` built by :func:`make_generator` from (seed, round, purpose).
  - Statistics are computed in float64. Kalman state is kept on CPU in float32 (§CP-7); its scalars are
    Python floats (float64).
  - NaN or Inf in any input raises ``ValueError``. fp16 / bf16 inputs are upcast.

Not implemented in this fast-track step (raise if requested): the ``--prism_prior`` score prior and the
``--prism_score fisher`` option (§1.5 A), rank-component masks (CP-6 item 3).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

__all__ = [
    'make_generator', 'as_f64', 'ema', 'ScoreEMA', 'water_fill', 'systematic_pps', 'allocate_client',
    'successive_sampling_pi', 'successive_sampling_pi_grouped', 'blend_weights', 'pooled_dispersion', 'tier_dispersion', 'bias_observation',
    'lambda_star', 'kalman_update', 'PrismLayerState', 'MODES', 's2j_factor', 'GATED',
]

MODES = ('eq3', 'hajek', 'ht', 'adaptive')
_PURPOSES = {'allocation': 1, 'probe': 2, 'fisher': 3, 'schedule': 4, 'validation': 5, 'fedhera_init': 6, 'rankhet_init': 7,
             'fedplora_init': 8, 'test': 99}


# ---------------------------------------------------------------------------------------------- utilities

def make_generator(seed: int, round_: int, purpose: str) -> np.random.Generator:
    """Private FedPRISM generator seeded from (seed, round, purpose) (§0.6). Independent of every global RNG."""
    return np.random.default_rng([int(seed), int(round_), _PURPOSES[purpose]])


def as_f64(x, name: str = 'input') -> torch.Tensor:
    """Convert numpy / torch / Python numbers to a float64 CPU tensor; fp16 and bf16 are upcast.
    Raises ValueError on NaN or Inf."""
    if isinstance(x, np.ndarray):
        t = torch.from_numpy(np.asarray(x, dtype=np.float64))
    elif torch.is_tensor(x):
        t = x.detach().to('cpu', torch.float64)
    else:
        t = torch.as_tensor(x, dtype=torch.float64)
    if not bool(torch.isfinite(t).all()):
        raise ValueError(f'{name} contains NaN or Inf')
    return t


def _np64(x, name: str) -> np.ndarray:
    a = np.asarray(x.detach().cpu().double().numpy() if torch.is_tensor(x) else x, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} contains NaN or Inf')
    return a


def ema(old: Optional[float], new: float, beta: float) -> float:
    """EMA with scale-free initialisation (§1.4, §1.5 A): the first observation sets the value directly."""
    return float(new) if old is None else beta * old + (1.0 - beta) * float(new)


# ---------------------------------------------------------------------------------------------- §1.5 A

class ScoreEMA:
    """Importance score s_j = sqrt(EMA_beta(mean_{i in C_j} u_ij^2)), u_ij = ||delta_ij|| / (lr_t K_i) (§1.5 A).

    Scale-free initialisation: the first observation sets the EMA. Unobserved layers get the median s of the
    observed layers; if none is observed, all s_j are equal (uniform allocation). ``n[j]`` counts observations.
    """

    def __init__(self, n_layers: int, beta: float = 0.9):
        self.l, self.beta = int(n_layers), float(beta)
        self.m2: List[Optional[float]] = [None] * self.l
        self.n: List[int] = [0] * self.l

    def update(self, j: int, norms: Sequence[float], lrs: Sequence[float], steps: Sequence[int]) -> None:
        """Record one round of contributors to layer j: their delta norms, learning rates and step counts."""
        norms = _np64(norms, 'norms')
        lrs = _np64(lrs, 'lrs')
        steps = _np64(steps, 'steps')
        if norms.size == 0:
            return
        if np.any(lrs <= 0) or np.any(steps <= 0):
            raise ValueError('lr and step count must be positive')
        u2 = (norms / (lrs * steps)) ** 2
        self.m2[j] = ema(self.m2[j], float(u2.mean()), self.beta)
        self.n[j] += 1

    def scores(self) -> np.ndarray:
        obs = np.array([m is not None for m in self.m2])
        if not obs.any():
            return np.ones(self.l)
        s = np.array([math.sqrt(m) if m is not None else np.nan for m in self.m2])
        return np.where(obs, s, float(np.median(s[obs])))

    def state_dict(self) -> dict:
        return {'l': self.l, 'beta': self.beta, 'm2': list(self.m2), 'n': list(self.n)}


# ---------------------------------------------------------------------------------------------- §1.5 B, C

def water_fill(s, c: float, eps: float, tol: float = 1e-12) -> np.ndarray:
    """Variance-optimal inclusion probabilities (§1.5 B): minimise sum_j s_j^2 / pi_j subject to
    sum_j pi_j = c, eps <= pi_j <= 1. KKT: pi_j = clip(lam * s_j, eps, 1), lam by bisection on
    [0, 1e12 / min positive s] to absolute tolerance ``tol`` on the sum. All-zero scores give c / l."""
    s = _np64(s, 'scores')
    l = s.shape[0]
    if np.any(s < 0):
        raise ValueError('scores must be non-negative')
    if not (l * eps <= c + 1e-15 and c <= l + 1e-15):
        raise ValueError(f'need l*eps <= c <= l, got l={l}, eps={eps}, c={c}')
    if c >= l:
        return np.ones(l)
    pos = s[s > 0]
    if pos.size == 0:
        return np.full(l, c / l)
    hi, lo = 1e12 / pos.min(), 0.0
    with np.errstate(over='ignore'):                   # lam * s may overflow to inf; clip maps it to 1
        total = lambda lam: np.clip(lam * s, eps, 1.0).sum()
        for _ in range(400):
            mid = 0.5 * (lo + hi)
            if total(mid) < c:
                lo = mid
            else:
                hi = mid
            if abs(total(hi) - c) <= tol and abs(total(lo) - c) <= tol:
                break
        return np.clip(hi * s, eps, 1.0)


def systematic_pps(pi, c: int, gen: np.random.Generator) -> np.ndarray:
    """Randomized systematic PPS (§1.5 C): exactly c distinct units with P(j selected) = pi_j.
    1. random permutation, 2. cumulative sums rescaled to total exactly c, 3. u ~ U[0,1),
    4. select the units whose interval contains u + k, k = 0..c-1. Returns sorted indices."""
    pi = _np64(pi, 'pi')
    l = pi.shape[0]
    c = int(c)
    if np.any(pi < 0) or np.any(pi > 1 + 1e-12):
        raise ValueError('pi must lie in [0, 1]')
    if abs(pi.sum() - c) > 1e-6 * max(c, 1):
        raise ValueError(f'sum(pi) = {pi.sum()} differs from c = {c}')
    if c >= l:
        return np.arange(l)
    perm = gen.permutation(l)
    cs = np.cumsum(pi[perm])
    cs *= c / cs[-1]                                   # remove floating-point drift
    u = gen.random()
    idx = np.searchsorted(cs, u + np.arange(c), side='right')
    idx = np.minimum(idx, l - 1)
    sel = np.sort(perm[idx])
    if np.unique(sel).size != c:                       # cannot happen when every pi <= 1
        raise RuntimeError('systematic PPS selected a unit twice')
    return sel


def allocate_client(scores, c: int, eps: float, gen: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """§1.5 B + C for one client: returns (pi [l], selected layer indices)."""
    pi = water_fill(scores, float(c), eps)
    return pi, systematic_pps(pi, int(c), gen)


GROUPED_DP_MAX_STATES = 2_000_000


def successive_sampling_pi_grouped(q, c: int) -> np.ndarray:
    """The same exact inclusion probabilities as the bitmask DP, for any l, when q takes few distinct values (CP-10d
    0040): units with equal q are exchangeable, so the draw is a Markov chain on the COUNTS already drawn from each
    group of equal q. From counts n, the next unit comes from group g with probability (N_g - n_g) q_g / (1 - sum_h n_h
    q_h) (successive sampling, as numpy draws), and pi_g = E[n_g after c draws] / N_g. Fed-HeLLo's 24-layer LLM
    layer_prob has 3 distinct values (1/18, 1/27, 1/54): at most 25^3 states."""
    q = _np64(q, 'q')
    l = q.shape[0]
    if c >= l:
        return np.ones(l)
    vals, inv = np.unique(q, return_inverse=True)
    N = np.bincount(inv, minlength=vals.shape[0])
    if int(np.prod(np.minimum(N, c) + 1, dtype=np.float64)) > GROUPED_DP_MAX_STATES:
        raise ValueError(f'grouped successive-sampling DP: {vals.shape[0]} distinct q values give too many states')
    level = {tuple([0] * vals.shape[0]): 1.0}
    for _ in range(int(c)):
        nxt = {}
        for n, p in level.items():
            rem = 1.0 - float(np.dot(n, vals))
            for g in range(vals.shape[0]):
                if n[g] < N[g] and vals[g] > 0:
                    m = n[:g] + (n[g] + 1,) + n[g + 1:]
                    nxt[m] = nxt.get(m, 0.0) + p * (N[g] - n[g]) * vals[g] / rem
        level = nxt
    expect = np.zeros(vals.shape[0])
    for n, p in level.items():
        expect += p * np.asarray(n, dtype=np.float64)
    return (expect / np.maximum(N, 1))[inv]


def successive_sampling_pi(q, c: int) -> np.ndarray:
    """Exact first-order inclusion probabilities of ``np.random.choice(l, c, replace=False, p=q)`` (successive
    sampling, used by Fed-HeLLo's GD-HLA allocation), by DP over bitmasks for l <= 20 (CP-4; CIFAR-100 / LEDGAR /
    DomainNet-121, 12 layers, unchanged), and over the counts of equal-q groups above that (CP-10d 0040: the 24-layer
    LLMs; successive_sampling_pi_grouped)."""
    q = _np64(q, 'q')
    l = q.shape[0]
    if l > 20:
        try:
            return successive_sampling_pi_grouped(q, c)
        except ValueError as e:
            raise ValueError(f'bitmask DP supports l <= 20 and the grouped DP does not apply: {e}') from e
    if c >= l:
        return np.ones(l)
    n = 1 << l
    masks = np.arange(n, dtype=np.int64)
    bits = ((masks[:, None] >> np.arange(l)) & 1).astype(np.float64)
    Q = bits @ q
    pc = bits.sum(1).astype(np.int64)
    f = np.zeros(n)
    f[0] = 1.0
    for k in range(1, c + 1):
        mk = masks[pc == k]
        acc = np.zeros(mk.shape[0])
        for j in range(l):
            sel = ((mk >> j) & 1).astype(bool)
            prev = mk[sel] ^ (1 << j)
            acc[sel] += f[prev] * q[j] / (1.0 - Q[prev])
        f[mk] = acc
    final = pc == c
    return (bits[final] * f[final, None]).sum(0)


# ---------------------------------------------------------------------------------------------- §1.3, §1.4

def blend_weights(omega, pi) -> Tuple[np.ndarray, np.ndarray]:
    """Eq. 3 and Hajek weights over C_j (§1.3): w3 = omega / sum omega, wh = (omega/pi) / sum(omega/pi)."""
    omega, pi = _np64(omega, 'omega'), _np64(pi, 'pi')
    if np.any(pi <= 0):
        raise ValueError('contributor pi must be positive')
    w3 = omega / omega.sum()
    r = omega / pi
    return w3, r / r.sum()


def pooled_dispersion(D: torch.Tensor) -> float:
    """Unbiased sample variance (trace) of the contributor deltas (§1.4): sum ||delta - mean||^2 / (|C|-1)."""
    if D.shape[0] < 2:
        raise ValueError('pooled dispersion needs |C| >= 2')
    return float(((D - D.mean(0)) ** 2).sum() / (D.shape[0] - 1))


def tier_dispersion(D: torch.Tensor, tiers) -> Optional[float]:
    """Pooled within-tier variance (§1.4, `per_tier`): sum over tiers of within-tier squared deviations,
    divided by (|C| - tiers present). None when that denominator is < 1 (the EMA is then NOT updated)."""
    tiers = np.asarray(tiers)
    ss, nt = 0.0, 0
    for t in np.unique(tiers):
        Dt = D[torch.from_numpy(tiers == t)]
        ss += float(((Dt - Dt.mean(0)) ** 2).sum())
        nt += 1
    den = D.shape[0] - nt
    return ss / den if den >= 1 else None


def bias_observation(D: torch.Tensor, w3: np.ndarray, wh: np.ndarray, sigma2: float) -> float:
    """One-round bias observation (§1.4): max(||AH - A3||^2 - sigma2 * sum (wh - w3)^2, 0)."""
    dw = torch.from_numpy(wh - w3)
    diff = dw @ D
    return max(float(diff @ diff) - sigma2 * float(((wh - w3) ** 2).sum()), 0.0)


def kish_ess(w) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2 of a weight vector: Var(sum w_i x_i) = sigma^2 sum w_i^2 for
    i.i.d. x_i, so a normalised weighting has the variance of an equal-weight mean of ess values (CP-10d 0013)."""
    w = np.asarray(w, dtype=np.float64)
    q = float(np.sum(w * w))
    return float(np.sum(w)) ** 2 / q if q > 0 else 0.0


def lambda_star(b: float, s2: float, w3: np.ndarray, wh: np.ndarray) -> float:
    """MSE-optimal blend weight on [0, 1] with the relative guard (§1.4, revision 8)."""
    num = b + s2 * (np.sum(w3 * w3) - np.sum(w3 * wh))
    den = b + s2 * np.sum((wh - w3) ** 2)
    if den <= 1e-12 * (b + s2 * np.sum(w3 * w3 + wh * wh)):
        return 0.0
    return float(np.clip(num / den, 0.0, 1.0))


def kalman_update(x: torch.Tensor, P: float, Q: float, Q_raw: float, A: torch.Tensor, R: float,
                  kmin: float, rho: float, trust: float):
    """One Kalman step of §1.5 E, items 2-6 (float64 vectors). Returns (applied, x_new, P, Q, Q_raw, K, clipped).
    P_pred = P + Q; K = max(P_pred / (P_pred + R), K_min); x += K (A - x); P = (1 - K) P_pred;
    Q_raw <- (1 - rho) Q_raw + rho (||innov||^2 - R - P_prev); Q = max(Q_raw, 1e-3 R) (clamp after the EMA);
    applied = x * min(1, trust ||A|| / max(||x||, 1e-12))."""
    P_prev = P
    P_pred = P_prev + Q
    K = max(P_pred / (P_pred + R), kmin) if (P_pred + R) > 0 else 1.0
    innov = A - x
    x = x + K * innov
    P = (1.0 - K) * P_pred
    Q_raw = (1.0 - rho) * Q_raw + rho * (float(innov @ innov) - R - P_prev)
    Q = max(Q_raw, 1e-3 * R)
    scale = min(1.0, trust * float(A.norm()) / max(float(x.norm()), 1e-12))
    return x * scale, x, P, Q, Q_raw, K, scale < 1.0


# ---------------------------------------------------------------------------------------------- CP-10d S1, S2

def s1_factor(D: torch.Tensor, wf: np.ndarray, A: torch.Tensor) -> Tuple[Optional[float], Optional[float]]:
    """S1 (CP-10d): positive-part James-Stein / Wiener factor from the SAME round's contributions.
    v = pooled_dispersion(D) * sum(wf^2) estimates the variance (trace) of the weighted estimate A of the layer
    mean update; s = max(0, 1 - v / ||A||^2). With |C| < 2 there is no same-round estimate: returns (None, None)
    and the caller applies A unchanged. Returns (s, v)."""
    if D.shape[0] < 2:
        return None, None
    v = pooled_dispersion(D) * float(np.sum(np.asarray(wf, dtype=np.float64) ** 2))
    a2 = float(A @ A)
    if a2 <= 0.0:
        return 1.0, v
    return max(0.0, 1.0 - v / a2), v


_T95 = {4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 11: 1.796, 12: 1.782, 13: 1.771,
        14: 1.761, 15: 1.753, 16: 1.746, 17: 1.740, 18: 1.734, 19: 1.729}   # one-sided t quantiles, alpha 0.05


def s2_gate(cos_hist: List[float], min_n: int = 5, alpha: float = 0.05) -> Tuple[bool, Optional[float]]:
    """S2 (CP-10d): open the gate (use the Kalman carry-over) only if the mean of the recent cos(z_t, z_t-1)
    values is significantly > 0: one-sided one-sample t-test, H0 mean <= 0, at level alpha, with at least min_n
    values. Returns (open, t statistic)."""
    n = len(cos_hist)
    if n < min_n:
        return False, None
    c = np.asarray(cos_hist, dtype=np.float64)
    sd = float(c.std(ddof=1))
    if sd <= 0:
        return bool(c.mean() > 0), None
    t = float(c.mean() / (sd / np.sqrt(n)))
    if alpha == 0.05 and (n - 1) in _T95:
        crit = _T95[n - 1]
    else:
        from scipy.stats import t as _t
        crit = float(_t.ppf(1 - alpha, n - 1))
    return t > crit, t


GATED = ('s2', 's2b', 's2j')   # stages with the correlation t-gate on the Kalman carry-over


def s2j_factor(z: torch.Tensor, e3: torch.Tensor, wf: np.ndarray, w3: np.ndarray,
               sigma2: Optional[float]) -> Tuple[float, Optional[float]]:
    """S2j (CP-10d 0020): positive-part James-Stein factor for shrinking the estimate z = wf . D toward the same
    round's Eq. 3 average e3 = w3 . D. The noise of z - e3 = (wf - w3) . D under the dispersion sigma2 (the per-client
    variance trace already used by lambda_star) is v = sigma2 * sum (wf - w3)^2, so the factor is
    max(0, 1 - v / ||z - e3||^2). No new constant. z == e3 (lambda 0, one contributor, or equal weights) gives
    factor 1 and the output e3; no statistics yet (sigma2 None) gives factor 1 (the output is z, which then equals e3
    because lambda is 0 before the first statistics). Returns (factor, v)."""
    d = z - e3
    d2 = float(d @ d)
    if sigma2 is None:
        return 1.0, None
    v = float(sigma2) * float(np.sum((np.asarray(wf, dtype=np.float64) - np.asarray(w3, dtype=np.float64)) ** 2))
    if d2 <= 0.0:
        return 1.0, v
    return max(0.0, 1.0 - v / d2), v


# ---------------------------------------------------------------------------------------------- §1.4 + §1.5 E

class PrismLayerState:
    """Server state of one inclusion unit (layer j): dispersion and bias EMAs (§1.4), the blend (§1.4) and
    the per-layer Kalman filter (§1.5 E).

    Parameters follow the spec flags: beta_agg = ``prism_beta_agg`` (0.9), kmin = ``prism_kmin`` (0.2),
    trust = ``prism_trust`` (2.0), rho = ``prism_q_rate`` (0.05), sigma_mode = ``prism_sigma``
    ('per_tier' default, 'pooled' ablation), kalman = ``prism_kalman`` (on), coast = ``prism_kalman_coast``.
    """

    def __init__(self, beta_agg: float = 0.9, kmin: float = 0.2, trust: float = 2.0, rho: float = 0.05,
                 sigma_mode: str = 'per_tier', kalman: bool = True, coast: bool = False, stage2: Optional[str] = None,
                 s2_window: int = 20, s2_min_n: int = 5, s2_alpha: float = 0.05, ess_guard: bool = False):
        if sigma_mode not in ('per_tier', 'pooled'):
            raise ValueError(sigma_mode)
        if stage2 not in (None, 's1', 's2', 's2b', 's2j'):
            raise ValueError(f'stage2 must be None, s1, s2, s2b or s2j, got {stage2}')
        if stage2 == 's1' and kalman:
            raise ValueError('stage2 s1 replaces the Kalman stage: use it with kalman off')
        if ess_guard and stage2 != 's2b':
            raise ValueError('ess_guard (S2c) is defined on top of stage2 s2b')
        if stage2 in GATED and not kalman:
            raise ValueError(f'stage2 {stage2} gates the Kalman stage: use it with kalman on')
        self.stage2, self.s2_window, self.s2_min_n, self.s2_alpha = stage2, s2_window, s2_min_n, s2_alpha
        self.ess_guard = bool(ess_guard)          # CP-10d 0013 (S2c): adaptive blend uses Eq. 3 when ESS(wh) < 2
        self.cos_hist: List[float] = []          # S2: cos(z_t, z_t-1) of this layer, most recent last
        self.prev_z: Optional[torch.Tensor] = None
        self.beta_agg, self.kmin, self.trust, self.rho = beta_agg, kmin, trust, rho
        self.sigma_mode, self.kalman, self.coast = sigma_mode, kalman, coast
        self.sigma2: Optional[float] = None        # pooled EMA; always the Kalman R (revision 9)
        self.sigma2_tier: Optional[float] = None   # per_tier EMA (revision 10)
        self.b: Optional[float] = None
        self.first_stat_round: Optional[int] = None
        self.n_stat = 0
        self.n_fallback = 0
        self.reset_kalman()
        self.last: Dict[str, object] = {}

    # -- Kalman state
    def reset_kalman(self) -> None:
        """Pass-through state (§1.5 E): used before the first statistics and after a shape change."""
        self.kf_init = False
        self.x: Optional[torch.Tensor] = None      # CPU float32
        self.P = self.Q = self.Q_raw = None

    def _sigma2_for_lambda(self) -> Tuple[Optional[float], bool]:
        """per_tier EMA once observed, pooled EMA before that ('fallback'); pooled mode always pooled."""
        if self.sigma_mode == 'per_tier' and self.sigma2_tier is not None:
            return self.sigma2_tier, False
        return self.sigma2, self.sigma_mode == 'per_tier'

    def step(self, D, omega, pi, tiers, mode: str = 'adaptive', round_: Optional[int] = None) -> Optional[torch.Tensor]:
        """One round for this layer.

        D: [|C_j|, d] contributor deltas (flattened layer vectors, any float dtype); omega: their weights
        within S_t (§1.1); pi: their inclusion probabilities pi_ij; tiers: their tier ids (for per_tier).
        Returns the applied update as a float64 CPU vector, or None when nothing is applied.
        """
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        D = as_f64(D, 'deltas')
        C = int(D.shape[0])
        self.diag_A = self.diag_x = None             # diagnostics only (CP-10c e): read by prism_average_lora
        if C == 0:                                  # §1.5 E: no contributors
            out = {'C': 0, 'applied': False}
            upd = None
            if self.kalman and self.kf_init:
                self.P = self.P + self.Q
                if self.coast:
                    upd = 0.5 * self.x.double()
                    out['applied'] = True
            self.last = out
            return upd
        omega, pi = _np64(omega, 'omega'), _np64(pi, 'pi')
        tiers = np.asarray(tiers)
        if not (omega.shape[0] == pi.shape[0] == tiers.shape[0] == C):
            raise ValueError('omega, pi, tiers must have one entry per contributor')
        if self.x is not None and self.x.shape[0] != D.shape[1]:
            self.reset_kalman()                      # §1.5 E: reset on shape change
        w3, wh = blend_weights(omega, pi)
        out: Dict[str, object] = {'C': C, 'sigma_per_tier_updated': False, 'sigma_fallback': False,
                                  'stats_updated': False}
        if C >= 2:                                   # §1.4: statistics only when |C_j| >= 2
            self.sigma2 = ema(self.sigma2, pooled_dispersion(D), self.beta_agg)
            if self.sigma_mode == 'per_tier':
                st = tier_dispersion(D, tiers)
                if st is not None:
                    self.sigma2_tier = ema(self.sigma2_tier, st, self.beta_agg)
                    out['sigma_per_tier_updated'] = True
            s2l, fallback = self._sigma2_for_lambda()
            out['sigma_fallback'] = fallback
            self.n_stat += 1
            self.n_fallback += int(fallback)
            self.b = ema(self.b, bias_observation(D, w3, wh, s2l), self.beta_agg)
            out['stats_updated'] = True
            if self.first_stat_round is None:
                self.first_stat_round = round_
        if mode == 'eq3':
            lam, wf = 0.0, w3
        elif mode == 'hajek':
            lam, wf = 1.0, wh
        elif mode == 'ht':                           # §1.3: unnormalised omega_i / pi_ij
            lam, wf = float('nan'), omega / pi
        else:
            s2l, _ = self._sigma2_for_lambda()
            lam = 0.0 if s2l is None else lambda_star(self.b, s2l, w3, wh)   # before first stats: Eq. 3
            if s2l is not None:   # diagnostics only: the relative guard of lambda_star returned 0
                den = self.b + s2l * np.sum((wh - w3) ** 2)
                out['lam_guard'] = bool(den <= 1e-12 * (self.b + s2l * np.sum(w3 * w3 + wh * wh)))
            if self.ess_guard and C >= 2 and kish_ess(wh) < 2.0:
                lam = 0.0                           # S2c: fewer than 2 effective Hajek contributors -> Eq. 3
                out['ess_guard'] = True
            wf = (1.0 - lam) * w3 + lam * wh
        A = torch.from_numpy(wf) @ D
        out.update(lam=lam, wf_sq=float(np.sum(wf * wf)), A_norm=float(A.norm()),
                   w_max=float(np.max(np.abs(wf))), ess_f=kish_ess(wf), ess_h=kish_ess(wh), ess_3=kish_ess(w3))
        self.diag_A = A
        if self.stage2 is not None:
            shrink, v_round = s1_factor(D, wf, A)
            out.update(s1_factor=shrink, s1_var=v_round)
            s1_out = A if shrink is None else shrink * A
        # closed-gate output: S2 applies the S1-shrunk update; S2b (CP-10d 0012) applies the plain estimate A
        # (the no-Kalman update); S2j (CP-10d 0020) shrinks A toward the same round's Eq. 3 average.
        # s1_factor is still computed and logged for S2b and S2j, as a diagnostic only.
        closed_out, closed_tag = (A, 'raw') if self.stage2 == 's2b' else (s1_out if self.stage2 else None, 's1')
        if self.stage2 == 's2j':
            e3 = torch.from_numpy(w3) @ D
            s2l_j, _ = self._sigma2_for_lambda()
            jf, jv = s2j_factor(A, e3, wf, w3, s2l_j)
            closed_out, closed_tag = e3 + jf * (A - e3), 's2j'
            out.update(s2j_factor=jf, s2j_var=jv, e3_norm=float(e3.norm()), z_minus_e3_norm=float((A - e3).norm()))
        if self.stage2 == 's1':
            out.update(applied_norm=float(s1_out.norm()))
            self.last = out
            return s1_out
        if self.stage2 in GATED:
            if self.prev_z is not None and self.prev_z.shape == A.shape:
                na, nb = float(A.norm()), float(self.prev_z.norm())
                if na > 0 and nb > 0:
                    self.cos_hist.append(float(A @ self.prev_z) / (na * nb))
                    self.cos_hist = self.cos_hist[-self.s2_window:]
            self.prev_z = A.clone()
            gate, tstat = s2_gate(self.cos_hist, self.s2_min_n, self.s2_alpha)
            out.update(s2_gate=gate, s2_t=tstat, s2_n=len(self.cos_hist))
        if not self.kalman:
            out.update(applied_norm=out['A_norm'])
            self.last = out
            return A
        if not self.kf_init:                         # pass-through until the first sigma2
            if self.sigma2 is not None:
                R = self.sigma2 * float(np.sum(wf * wf))
                self.x = A.to(torch.float32).clone()
                self.P = self.Q = self.Q_raw = R
                self.kf_init = True
                out.update(K=1.0, R=R, clip=False)
            if self.stage2 in GATED and not out['s2_gate']:
                out.update(applied_norm=float(closed_out.norm()), s2_applied=closed_tag)
                self.last = out
                return closed_out
            out.update(applied_norm=out['A_norm'])
            self.last = out
            return A
        R = self.sigma2 * float(np.sum(wf * wf))     # always the pooled EMA (revision 9)
        x_prev = self.x.double()
        diag_pre = dict(P_pred=float(self.P + self.Q), innov_norm=float((A - x_prev).norm()),
                        x_prev_norm=float(x_prev.norm()))   # diagnostics only (CP-10c)
        applied, x, self.P, self.Q, self.Q_raw, K, clipped = kalman_update(
            x_prev, self.P, self.Q, self.Q_raw, A, R, self.kmin, self.rho, self.trust)
        self.x = x.to(torch.float32)
        self.diag_x = x
        out.update(K=K, R=R, P=self.P, Q=self.Q, clip=clipped, Q_raw=self.Q_raw, x_norm=float(x.norm()),
                   applied_norm=float(applied.norm()), **diag_pre)
        if self.stage2 in GATED:
            # the filter keeps running (x, P, Q stay current); its output is applied only when the gate is open
            out['s2_applied'] = 'kalman' if out['s2_gate'] else closed_tag
            if not out['s2_gate']:
                out['applied_norm'] = float(closed_out.norm())
                self.last = out
                return closed_out
        self.last = out
        return applied

    def state_dict(self) -> dict:
        return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in self.__dict__.items() if k != 'last'}
