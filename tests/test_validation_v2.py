"""V2 (docs/VALIDATION.md): the temporal stage against hand-written references.
Nesting of S2j and S2 / S1 / S2b closed-gate outputs is in tests/test_cp10d_s2j.py and tests/test_cp10d_stage2.py
(run as part of V2); this file adds: the Kalman predict/update equations against a hand-written 1-D reference over a
sequence, the adaptive Q floor / clamp, K_min, the trust clip, the |C| = 0 predict-only rule, the gate's critical
values against scipy and the gate decision on hand-made cosine histories."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import t as student_t

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils.prism import PrismLayerState, _T95, kalman_update, s2_gate  # noqa: E402


def hand_kalman(seq_A, seq_R, kmin=0.2, rho=0.05, trust=2.0):
    """Scalar (d = 1) reference written from the spec text: init x = A, P = Q = Q_raw = R; then per step
    P_pred = P + Q; K = max(P_pred / (P_pred + R), kmin); x += K (A - x); P = (1 - K) P_pred;
    Q_raw = (1 - rho) Q_raw + rho (innov^2 - R - P_prev); Q = max(Q_raw, 1e-3 R); out = x min(1, trust |A| / |x|)."""
    out, x, P, Q, Qr = [], None, None, None, None
    for A, R in zip(seq_A, seq_R):
        if x is None:
            x, P, Q, Qr = A, R, R, R
            out.append((A, None, P, Q))
            continue
        Pp = P + Q
        K = max(Pp / (Pp + R), kmin)
        innov = A - x
        x = x + K * innov
        Pprev, P = P, (1 - K) * Pp
        Qr = (1 - rho) * Qr + rho * (innov * innov - R - Pprev)
        Q = max(Qr, 1e-3 * R)
        out.append((x * min(1.0, trust * abs(A) / max(abs(x), 1e-12)), K, P, Q))
    return out


def test_kalman_equations_match_1d_reference():
    rng = np.random.default_rng(0)
    st = PrismLayerState(kalman=True, stage2=None, sigma_mode='pooled')
    As, Rs, got = [], [], []
    for t in range(30):
        D = torch.from_numpy(0.3 * math.sin(t / 3) + rng.standard_normal((3, 1)) * (0.1 + 0.5 * (t % 5 == 0)))
        upd = st.step(D, np.ones(3) / 3, np.ones(3), np.zeros(3, dtype=int), mode='eq3', round_=t)
        As.append(float(D.mean()))
        Rs.append(st.sigma2 * 3 * (1 / 3) ** 2)
        got.append((float(upd[0]), st.last.get('K'), st.P, st.Q))
    ref = hand_kalman(As, Rs)
    for t, (g, r) in enumerate(zip(got, ref)):
        assert g[0] == pytest.approx(r[0], rel=1e-6, abs=1e-7), t      # x is stored in float32 between rounds
        if r[1] is not None:
            assert g[1] == pytest.approx(r[1], rel=1e-6) and g[2] == pytest.approx(r[2], rel=1e-6)
            assert g[3] == pytest.approx(r[3], rel=1e-5)


def test_q_floor_kmin_and_trust_clip():
    x = torch.tensor([1.0], dtype=torch.float64)
    # innovation smaller than R + P: Q_raw goes negative, Q is clamped to 1e-3 R
    applied, x1, P, Q, Qr, K, clip = kalman_update(x, 1.0, 1.0, 1.0, torch.tensor([1.01], dtype=torch.float64),
                                                   R=100.0, kmin=0.2, rho=0.05, trust=2.0)
    assert Qr < 0 and Q == pytest.approx(1e-3 * 100.0)
    assert K == pytest.approx(0.2)                                    # P_pred / (P_pred + R) = 2 / 102 < K_min
    # trust clip: ||x|| > 2 ||A|| -> scaled to 2 ||A||
    applied, x1, *_ , clip = kalman_update(torch.tensor([10.0], dtype=torch.float64), 1.0, 1.0, 1.0,
                                           torch.tensor([0.1], dtype=torch.float64), R=100.0, kmin=0.2, rho=0.05,
                                           trust=2.0)
    assert clip and float(applied.abs()) == pytest.approx(0.2) and float(x1) > 0.2


def test_no_contributor_round_is_predict_only():
    st = PrismLayerState(kalman=True, stage2=None)
    for t in range(3):
        st.step(torch.randn(3, 4, dtype=torch.float64), np.ones(3) / 3, np.ones(3), np.arange(3), mode='eq3', round_=t)
    x, P, Q = st.x.clone(), st.P, st.Q
    assert st.step(torch.zeros((0, 4)), [], [], [], mode='eq3', round_=3) is None
    assert torch.equal(st.x, x) and st.P == pytest.approx(P + Q) and st.Q == Q


def test_gate_critical_values_and_decisions():
    for df, c in _T95.items():
        assert c == pytest.approx(student_t.ppf(0.95, df), abs=5e-4), df
    assert s2_gate([0.5] * 4) == (False, None)                        # fewer than 5 values
    assert s2_gate([0.3] * 5)[0] is True and s2_gate([-0.3] * 5)[0] is False   # sd = 0: sign of the mean
    h = [0.2, 0.25, 0.15, 0.22, 0.18]
    t = np.mean(h) / (np.std(h, ddof=1) / math.sqrt(5))
    assert s2_gate(h) == (t > student_t.ppf(0.95, 4), pytest.approx(t))
    rng = np.random.default_rng(1)
    for _ in range(500):                                              # agreement with the exact quantile
        n = int(rng.integers(5, 21))
        h = list(rng.normal(rng.uniform(-0.1, 0.3), 0.3, n))
        tt = np.mean(h) / (np.std(h, ddof=1) / math.sqrt(n))
        if abs(tt - student_t.ppf(0.95, n - 1)) > 5e-4:
            assert s2_gate(h)[0] == bool(tt > student_t.ppf(0.95, n - 1))
