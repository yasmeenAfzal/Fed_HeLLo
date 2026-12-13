"""CP-10d 0007b: S1 (within-round positive-part James-Stein shrinkage) and S2 (correlation-gated Kalman stage).
Unit checks of the maths on PrismLayerState, plus engine runs on the tiny config (CPU)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils.prism import PrismLayerState, pooled_dispersion, s1_factor, s2_gate  # noqa: E402


def _round(rng, C=4, d=12, mean=None, noise=1.0):
    mean = torch.zeros(d, dtype=torch.float64) if mean is None else mean
    D = mean + noise * torch.from_numpy(rng.standard_normal((C, d)))
    return D, np.ones(C) / C, np.ones(C), np.zeros(C, dtype=int)


def test_s1_factor_formula():
    rng = np.random.default_rng(0)
    D, w, _, _ = _round(rng, C=5, d=30, mean=torch.full((30,), 0.7, dtype=torch.float64))
    A = torch.from_numpy(w) @ D
    s, v = s1_factor(D, w, A)
    v_ref = pooled_dispersion(D) * float(np.sum(w ** 2))
    assert v == pytest.approx(v_ref) and s == pytest.approx(max(0.0, 1 - v_ref / float(A @ A)))
    assert 0.0 < s < 1.0


def test_s1_factor_edge_cases():
    D = torch.ones((1, 5), dtype=torch.float64)
    assert s1_factor(D, np.ones(1), D[0]) == (None, None)          # |C| < 2: A applied unchanged
    rng = np.random.default_rng(1)
    D, w, _, _ = _round(rng, C=6, d=8, noise=1.0)                     # pure noise: clipped at 0 is allowed
    s, _ = s1_factor(D, w, torch.from_numpy(w) @ D)
    assert s >= 0.0
    D = torch.ones((3, 4), dtype=torch.float64)                       # no dispersion: s = 1
    s, v = s1_factor(D, np.ones(3) / 3, torch.ones(4, dtype=torch.float64))
    assert s == 1.0 and v == 0.0


def test_s2_gate():
    assert s2_gate([0.9, 0.9, 0.9, 0.9]) == (False, None)            # n < 5
    ok, t = s2_gate([0.5, 0.6, 0.55, 0.62, 0.58, 0.49])
    assert ok and t > 2.015
    ok, t = s2_gate([0.1, -0.1, 0.05, -0.05, 0.02, -0.03])
    assert not ok
    from scipy.stats import t as tdist
    c = np.array([0.3, 0.1, 0.2, 0.05, 0.25])
    tt = c.mean() / (c.std(ddof=1) / np.sqrt(5))
    assert s2_gate(list(c))[0] == (tt > tdist.ppf(0.95, 4))


def test_stage2_flag_validation():
    with pytest.raises(ValueError):
        PrismLayerState(kalman=True, stage2='s1')
    with pytest.raises(ValueError):
        PrismLayerState(kalman=False, stage2='s2')
    with pytest.raises(ValueError):
        PrismLayerState(kalman=False, stage2='s3')


def test_s1_layer_applies_shrunk_A():
    rng = np.random.default_rng(2)
    st = PrismLayerState(kalman=False, stage2='s1')
    D, w, pi, tiers = _round(rng, mean=torch.full((12,), 0.5, dtype=torch.float64))
    upd = st.step(D, w, pi, tiers, mode='eq3', round_=0)
    A = torch.from_numpy(w) @ D
    assert torch.allclose(upd, st.last['s1_factor'] * A)
    assert st.last['applied_norm'] == pytest.approx(float(upd.norm()))


def test_s2_closed_equals_s1_and_open_uses_kalman():
    rng = np.random.default_rng(3)
    s1 = PrismLayerState(kalman=False, stage2='s1')
    s2 = PrismLayerState(kalman=True, stage2='s2')
    kf = PrismLayerState(kalman=True)
    mean = torch.full((12,), 0.5, dtype=torch.float64)                # persistent mean: cos(z_t, z_t-1) > 0
    opened = False
    for t in range(12):
        D, w, pi, tiers = _round(rng, mean=mean, noise=0.3)
        u1 = s1.step(D, w, pi, tiers, mode='eq3', round_=t)
        u2 = s2.step(D, w, pi, tiers, mode='eq3', round_=t)
        uk = kf.step(D, w, pi, tiers, mode='eq3', round_=t)
        if s2.last['s2_gate']:
            opened = True
            assert torch.allclose(u2, uk) and s2.last.get('s2_applied', 'kalman') == 'kalman'
        else:
            assert torch.equal(u2, u1)
        # the filter keeps running whatever the gate says
        assert (s2.x is None) == (kf.x is None) and (s2.x is None or torch.equal(s2.x, kf.x))
    assert opened and len(s2.cos_hist) == 11


def test_s2b_closed_applies_plain_estimate_and_open_equals_s2():
    """CP-10d 0012: S2b = S2 when the gate is open; a closed gate applies A (the no-Kalman update), not S1."""
    rng = np.random.default_rng(3)
    s2 = PrismLayerState(kalman=True, stage2='s2')
    s2b = PrismLayerState(kalman=True, stage2='s2b')
    nk = PrismLayerState(kalman=False)
    mean = torch.full((12,), 0.5, dtype=torch.float64)
    opened = closed = False
    for t in range(12):
        D, w, pi, tiers = _round(rng, mean=mean, noise=0.3)
        u2 = s2.step(D, w, pi, tiers, mode='eq3', round_=t)
        ub = s2b.step(D, w, pi, tiers, mode='eq3', round_=t)
        un = nk.step(D, w, pi, tiers, mode='eq3', round_=t)
        assert s2b.last['s2_gate'] == s2.last['s2_gate']                 # same gate statistic
        if s2b.last['s2_gate']:
            opened = True
            assert torch.equal(ub, u2) and s2b.last['s2_applied'] == 'kalman'
        else:
            closed = True
            assert torch.equal(ub, un) and s2b.last.get('s2_applied', 'raw') == 'raw'
        assert (s2b.x is None) == (s2.x is None) and (s2b.x is None or torch.equal(s2b.x, s2.x))
    assert opened and closed
    with pytest.raises(ValueError):
        PrismLayerState(kalman=False, stage2='s2b')


def test_s2c_ess_guard_uses_eq3_below_two_effective_contributors():
    """CP-10d 0013: with prism_ess_guard (S2c), a layer-round whose Hajek weights have Kish ESS < 2 is averaged
    with Eq. 3 (lambda = 0); with ESS >= 2 it is the S2b blend unchanged."""
    from utils.prism import kish_ess
    assert kish_ess([0.5, 0.5]) == pytest.approx(2.0) and kish_ess([1.0]) == pytest.approx(1.0)
    assert kish_ess([0.9, 0.1]) == pytest.approx(1 / 0.82)
    rng = np.random.default_rng(5)
    b = PrismLayerState(kalman=True, stage2='s2b')
    c = PrismLayerState(kalman=True, stage2='s2b', ess_guard=True)
    seen = {True: 0, False: 0}
    for t in range(10):
        D, w, _, tiers = _round(rng, C=2, noise=1.0)
        pi = np.array([0.9, 0.1]) if t % 2 else np.array([0.5, 0.5])   # ESS(wh) 1.22 or 2.0
        tiers = np.array([0, 1])
        ub = b.step(D, w, pi, tiers, mode='adaptive', round_=t)
        uc = c.step(D, w, pi, tiers, mode='adaptive', round_=t)
        g = bool(c.last.get('ess_guard'))
        seen[g] += 1
        assert g == (c.last['ess_h'] < 2.0)
        assert c.last['ess_f'] == pytest.approx(kish_ess(np.full(2, 0.5)) if g else c.last['ess_f'])
        if g:
            assert c.last['lam'] == 0.0
        else:
            assert c.last['lam'] == pytest.approx(b.last['lam'])
        assert set(('w_max', 'ess_h', 'ess_3')) <= set(c.last)
        if t == 0:
            assert torch.equal(ub, uc)          # stats not yet available: both Eq. 3
    assert seen[True] and seen[False]
    with pytest.raises(ValueError):
        PrismLayerState(kalman=True, stage2='s2', ess_guard=True)


def test_s2_gate_stays_closed_on_uncorrelated_rounds():
    rng = np.random.default_rng(4)
    s2 = PrismLayerState(kalman=True, stage2='s2')
    for t in range(25):
        D, w, pi, tiers = _round(rng, noise=1.0)
        s2.step(D, w, pi, tiers, mode='eq3', round_=t)
    assert len(s2.cos_hist) == 20 and s2.last['s2_n'] == 20


# ------------------------------------------------------------------------------------------- engine (tiny)

def run(tmp, cfg):
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    out = tmp / cfg
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [
        str(REPO / 'tests' / 'golden' / 'capture.py'), '--engine', 'fedprism', '--precision', 'no',
        '--config_name', f'experiments/golden/{cfg}.yaml', '--out', str(out)]
    subprocess.run(cmd, cwd=str(REPO), check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    logdir = Path(str(out) + '_run') / 'log' / 'prism'
    logs = {n: [json.loads(x) for x in (logdir / n).read_text().splitlines()]
            for n in ('rounds.jsonl', 'layers.jsonl')}
    logs['man'] = json.loads((logdir / 'run_manifest.json').read_text())
    return json.loads(Path(str(out) + '.json').read_text()), logs


@pytest.fixture(scope='module')
def eng(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('cp10d_s')
    return {n: run(tmp, n) for n in ['tiny_arm_fedprism_nokalman', 'tiny_arm_fedprism_s1', 'tiny_arm_fedprism_s2',
                                     'tiny_arm_fedprism_s2b', 'tiny_arm_fedprism_s2c']}


def test_engine_s1_logs_and_differs_from_nokalman(eng):
    s1 = eng['tiny_arm_fedprism_s1']
    rows = [r for r in s1[1]['layers.jsonl'] if r['C'] >= 2]
    assert rows and all(0.0 <= r['s1_factor'] <= 1.0 and r['s1_var'] >= 0 for r in rows)
    assert all(r['stage2'] == 's1' for r in s1[1]['rounds.jsonl'])
    nk = eng['tiny_arm_fedprism_nokalman']
    r0 = sorted(s1[0]['rounds'])[0]
    assert s1[0]['rounds'][r0]['losses'] == nk[0]['rounds'][r0]['losses']   # same start, same round-0 training
    assert any(s1[0]['rounds'][t]['global_sha'] != nk[0]['rounds'][t]['global_sha'] for t in s1[0]['rounds'])


def test_engine_s2_closed_gate_equals_s1(eng):
    s1, s2 = eng['tiny_arm_fedprism_s1'], eng['tiny_arm_fedprism_s2']
    assert all(r['s2_gate'] is False for r in s2[1]['layers.jsonl'] if r['C'] >= 1)
    for t in s1[0]['rounds']:
        assert s1[0]['rounds'][t]['global_sha'] == s2[0]['rounds'][t]['global_sha'], t


def test_engine_s2b_closed_gate_equals_nokalman(eng):
    nk, b = eng['tiny_arm_fedprism_nokalman'], eng['tiny_arm_fedprism_s2b']
    assert all(r['s2_gate'] is False for r in b[1]['layers.jsonl'] if r['C'] >= 1)
    assert all(r['stage2'] == 's2b' for r in b[1]['rounds.jsonl'])
    for t in nk[0]['rounds']:
        assert nk[0]['rounds'][t]['global_sha'] == b[0]['rounds'][t]['global_sha'], t


def test_engine_weight_logging_matches_offline_recomputation(eng):
    """CP-10d 0013: the logged blend-weight fields equal what diagnose_budget.py recomputes for older runs
    (pi from the previous round's s_j, contributors, uniform weights, logged lambda)."""
    sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
    from diagnose_budget import weight_rows
    for name in ('tiny_arm_fedprism_nokalman', 'tiny_arm_fedprism_s2c'):
        cap, logs = eng[name]
        rows = logs['layers.jsonl']
        assert any(r.get('ess_f') is not None for r in rows)
        man = logs['man']
        stripped = [{k: v for k, v in r.items() if k not in ('ess_f', 'ess_h', 'ess_3', 'w_max')} for r in rows]
        rec, src = weight_rows({'man': man, 'rounds': logs['rounds.jsonl']}, stripped)
        assert src == 'recomputed'
        n = 0
        for a, b in zip(rows, rec):
            if a.get('C', 0) >= 1 and b.get('ess_f') is not None:
                n += 1
                for k in ('ess_f', 'ess_h', 'ess_3', 'w_max'):
                    assert b[k] == pytest.approx(a[k], rel=1e-6), (name, a['round'], a['layer'], k)
        assert n > 0


def test_engine_s2c_flags(eng):
    _, logs = eng['tiny_arm_fedprism_s2c']
    assert all(r['stage2'] == 's2b' for r in logs['rounds.jsonl'])
    rows = [r for r in logs['layers.jsonl'] if r.get('C', 0) >= 2]
    assert rows and all(r['ess_h'] is not None for r in rows)
    # the guard can only fire once lambda* is computed (after the first statistics), and then exactly when ESS_h < 2
    assert all(r['ess_h'] < 2.0 for r in rows if r['ess_guard'])
    assert all(r['lambda'] == 0.0 for r in rows if r['ess_guard'])
