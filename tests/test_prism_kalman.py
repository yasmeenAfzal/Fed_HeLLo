"""CP-7: Kalman stage (§1.5 E) inside PrismLayerState. CPU only."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.prism import PrismLayerState  # noqa: E402

D_DIM = 16


def _round(rng, target, C=4, noise=1.0):
    D = target[None] + rng.normal(size=(C, D_DIM)) * noise / np.sqrt(D_DIM)
    return D, np.full(C, 1.0 / C), np.full(C, 0.5), np.array([0, 0, 1, 1][:C])


def test_kalman_beats_raw_on_slow_drift():
    """Local-level model: a slowly drifting target observed through noisy rounds. The filtered state is
    closer to the target than the raw aggregate."""
    rng = np.random.default_rng(0)
    kal, raw = PrismLayerState(kalman=True), PrismLayerState(kalman=False)
    T = np.zeros(D_DIM)
    e_k, e_r = [], []
    for t in range(400):
        T = T + rng.normal(size=D_DIM) * np.sqrt(0.01 / D_DIM)
        D, om, pi, tiers = _round(rng, T)
        kal.step(D, om, pi, tiers, mode='eq3')
        a = raw.step(D, om, pi, tiers, mode='eq3')
        if t >= 100:
            e_k.append(float(((kal.x.double().numpy() - T) ** 2).sum()))
            e_r.append(float(((a.numpy() - T) ** 2).sum()))
    assert np.mean(e_k) < 0.6 * np.mean(e_r)


def test_floor_keeps_tracking_after_step_change():
    rng = np.random.default_rng(1)
    st = PrismLayerState(kalman=True, kmin=0.2)
    T = np.zeros(D_DIM)
    for t in range(200):
        st.step(*_round(rng, T, noise=0.1), mode='eq3')
    T = np.full(D_DIM, 5.0)                           # jump of squared size 400
    for t in range(40):
        st.step(*_round(rng, T, noise=0.1), mode='eq3')
    assert float(((st.x.double().numpy() - T) ** 2).sum()) < 0.01 * 400


def test_trust_region_bounds_update():
    rng = np.random.default_rng(2)
    st = PrismLayerState(kalman=True, trust=2.0)
    big = np.full(D_DIM, 10.0)
    for t in range(30):
        st.step(*_round(rng, big, noise=0.01), mode='eq3')
    D, om, pi, tiers = _round(rng, np.full(D_DIM, 1e-3), noise=1e-5)
    u = st.step(D, om, pi, tiers, mode='eq3')
    A = torch.from_numpy(om @ D)
    assert float(u.norm()) <= 2.0 * float(A.norm()) * (1 + 1e-9)
    assert st.last['clip'] is True


def test_zero_contributors():
    rng = np.random.default_rng(3)
    st = PrismLayerState(kalman=True)
    for t in range(5):
        st.step(*_round(rng, np.ones(D_DIM)), mode='eq3')
    P0, Q0, x0 = st.P, st.Q, st.x.clone()
    assert st.step(np.zeros((0, D_DIM)), [], [], [], mode='eq3') is None
    assert np.isclose(st.P, P0 + Q0) and torch.equal(st.x, x0)
    coast = PrismLayerState(kalman=True, coast=True)
    for t in range(5):
        coast.step(*_round(rng, np.ones(D_DIM)), mode='eq3')
    u = coast.step(np.zeros((0, D_DIM)), [], [], [], mode='eq3')
    assert torch.allclose(u, 0.5 * coast.x.double())


def test_reset_on_shape_change():
    rng = np.random.default_rng(4)
    st = PrismLayerState(kalman=True)
    for t in range(5):
        st.step(*_round(rng, np.ones(D_DIM)), mode='eq3')
    assert st.kf_init
    D = rng.normal(size=(3, D_DIM + 4))
    u = st.step(D, np.full(3, 1 / 3), np.full(3, 0.5), np.array([0, 1, 2]), mode='eq3')
    assert st.kf_init and st.x.shape[0] == D_DIM + 4   # re-initialised from this round (sigma2 exists)
    assert torch.allclose(u, torch.from_numpy(np.full(3, 1 / 3) @ D))      # first round after reset: pass-through


def test_state_is_cpu_float32():
    rng = np.random.default_rng(5)
    st = PrismLayerState(kalman=True)
    for t in range(3):
        st.step(*_round(rng, np.ones(D_DIM)), mode='adaptive')
    assert st.x.dtype == torch.float32 and st.x.device.type == 'cpu'
