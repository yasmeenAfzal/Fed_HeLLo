"""CP-10d 0020: S2j = S2 with a closed gate applying positive-part James-Stein shrinkage of the estimate z toward the
same round's Eq. 3 average e3: x = e3 + max(0, 1 - v / ||z - e3||^2) (z - e3), v = sigma2 sum (wf - w3)^2, sigma2 the
dispersion lambda_star uses. Unit checks of the maths and the nesting, plus a tiny engine run (CPU)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils.prism import PrismLayerState, blend_weights, s2j_factor  # noqa: E402


def _round(rng, C=4, d=12, mean=0.0, noise=1.0, pi=None):
    D = mean + noise * torch.from_numpy(rng.standard_normal((C, d)))
    pi = np.ones(C) if pi is None else np.asarray(pi, dtype=float)
    return D, np.ones(C) / C, pi, np.arange(C) % 3


def test_s2j_factor_limits():
    z, e3 = torch.tensor([1.0, 2.0], dtype=torch.float64), torch.tensor([1.0, 2.0], dtype=torch.float64)
    assert s2j_factor(z, e3, np.array([.5, .5]), np.array([.5, .5]), 3.0) == (1.0, 0.0)    # z == e3: output e3
    assert s2j_factor(z + 1, e3, np.array([.7, .3]), np.array([.5, .5]), None) == (1.0, None)  # no stats yet
    f, v = s2j_factor(z + 1, e3, np.array([.7, .3]), np.array([.5, .5]), 3.0)
    assert v == pytest.approx(3.0 * 0.08) and f == pytest.approx(1 - 0.24 / 2.0)
    f, _ = s2j_factor(z + 0.01, e3, np.array([.7, .3]), np.array([.5, .5]), 3.0)
    assert f == 0.0                                                                   # noise-dominated: Eq. 3


def test_s2j_closed_gate_formula_and_nesting():
    """Closed gate: the output is e3 + f (z - e3) with the logged factor. With equal pi (Hajek = Eq. 3) it is Eq. 3
    exactly, i.e. the plain no-Kalman update (= S2b closed). The Kalman state and the gate equal S2's."""
    rng = np.random.default_rng(1)
    j = PrismLayerState(kalman=True, stage2='s2j')
    s2 = PrismLayerState(kalman=True, stage2='s2')
    nk = PrismLayerState(kalman=False)
    for t in range(8):
        pi = [0.9, 0.2, 0.5, 0.3] if t % 2 else [1.0, 1.0, 1.0, 1.0]
        D, w, pi, tiers = _round(rng, pi=pi)
        uj = j.step(D, w, pi, tiers, mode='adaptive', round_=t)
        u2 = s2.step(D, w, pi, tiers, mode='adaptive', round_=t)
        un = nk.step(D, w, pi, tiers, mode='adaptive', round_=t)
        assert j.last['s2_gate'] is False and j.last['s2_applied'] == 's2j'
        assert j.last['s2_gate'] == s2.last['s2_gate']
        assert (j.x is None) == (s2.x is None) and (j.x is None or torch.equal(j.x, s2.x))
        w3, _ = blend_weights(w, pi)
        e3 = torch.from_numpy(w3) @ D
        z = j.diag_A
        f = j.last['s2j_factor']
        assert 0.0 <= f <= 1.0
        assert torch.allclose(uj, e3 + f * (z - e3), atol=1e-12)
        if t % 2 == 0:                                   # equal pi: z == e3, the output is Eq. 3 = the no-Kalman A
            assert torch.allclose(uj, e3) and torch.allclose(uj, un)
        if j.last['lam'] == 0.0:
            assert torch.allclose(uj, e3)
    with pytest.raises(ValueError):
        PrismLayerState(kalman=False, stage2='s2j')


def test_s2j_open_gate_equals_s2():
    rng = np.random.default_rng(3)
    j = PrismLayerState(kalman=True, stage2='s2j')
    s2 = PrismLayerState(kalman=True, stage2='s2')
    opened = False
    for t in range(14):
        D, w, pi, tiers = _round(rng, mean=0.5, noise=0.3)
        uj = j.step(D, w, pi, tiers, mode='eq3', round_=t)
        u2 = s2.step(D, w, pi, tiers, mode='eq3', round_=t)
        if j.last['s2_gate']:
            opened = True
            assert torch.equal(uj, u2) and j.last['s2_applied'] == 'kalman'
    assert opened


def test_s2j_does_not_shrink_to_zero_with_few_noisy_contributors():
    """The failure mode of S2's closed gate (exploratory reading 2026-12-14): with few, noisy contributors S1's factor
    reaches 0 and S2 applies a zero update; S2j applies at least the Eq. 3 average in those rounds."""
    rng = np.random.default_rng(7)
    j = PrismLayerState(kalman=True, stage2='s2j')
    s2 = PrismLayerState(kalman=True, stage2='s2')
    zero_rounds = 0
    for t in range(10):
        D, w, pi, tiers = _round(rng, C=2, mean=0.05, noise=2.0, pi=[0.9, 0.1])
        uj = j.step(D, w, pi, tiers, mode='adaptive', round_=t)
        u2 = s2.step(D, w, pi, tiers, mode='adaptive', round_=t)
        if s2.last.get('s1_factor') == 0.0 and not s2.last['s2_gate']:
            zero_rounds += 1
            e3 = torch.from_numpy(blend_weights(w, pi)[0]) @ D
            assert float(u2.norm()) == 0.0 and float(uj.norm()) > 0.0
            assert torch.allclose(uj, e3 + j.last['s2j_factor'] * (j.diag_A - e3))
    assert zero_rounds > 0


@pytest.mark.skipif(not os.environ.get('FEDPRISM_CAPTURE_WRAPPER'), reason='needs the offline tiny wrapper')
def test_engine_s2j_tiny(tmp_path):
    sys.path.insert(0, str(REPO / 'tests'))
    from test_cp10d_stage2 import run
    _, logs = run(tmp_path, 'tiny_arm_fedprism_s2j')
    assert all(r['stage2'] == 's2j' for r in logs['rounds.jsonl'])
    rows = [r for r in logs['layers.jsonl'] if r.get('C', 0) >= 1]
    assert rows and all(r['s2_gate'] is False and r['s2_applied'] == 's2j' for r in rows)
    assert all(0.0 <= r['s2j_factor'] <= 1.0 for r in rows)
    assert any(r['mean_s2j_factor'] is not None for r in logs['rounds.jsonl'])


# ------------------------------------------------------------------------------------------- decision rule
def _fake(tmp_path, s2j_val, collapse_at=None, s2=0.50, s2b=0.52):
    import json
    sys.path.insert(0, str(REPO / 'tests'))
    from test_cp10_diagnosis import _run
    for s in ('main', 'budget_3_6_12', 'k5'):
        for k in range(5):
            _run(tmp_path, s, 'fedprism_s2', k, [s2] * 12)
            _run(tmp_path, s, 'fedprism_s2b', k, [s2b] * 12)
            d = _run(tmp_path, s, 'fedprism_s2j', k, [s2j_val] * 12)
            if collapse_at == (s, k):
                rows = [json.loads(x) for x in (d / 'eval.jsonl').read_text().splitlines()]
                rows[5]['val_stats']['n_classes_pred'] = 1
                (d / 'eval.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


@pytest.mark.parametrize('val,collapse,want', [(0.52, None, 'fedprism_s2j'), (0.53, None, 'fedprism_s2j'),
                                               (0.519, None, 'fedprism_s2'), (0.60, ('k5', 3), 'fedprism_s2')])
def test_s2j_acceptance_rule(tmp_path, val, collapse, want):
    sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
    from cp10_runs import load_runs
    from select_cp10 import accept_s2j
    _fake(tmp_path, val, collapse)
    msgs = []
    got = accept_s2j(load_runs([tmp_path / 'log'], verbose=False), [0, 1, 2, 3, 4], 12, out=msgs.append)
    assert got == want
    assert ('ACCEPTED' if want == 'fedprism_s2j' else 'REJECTED') in msgs[-1]


def test_s2j_acceptance_refuses_missing(tmp_path):
    sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
    from cp10_runs import load_runs
    from select_cp10 import accept_s2j
    sys.path.insert(0, str(REPO / 'tests'))
    from test_cp10_diagnosis import _run
    _run(tmp_path, 'main', 'fedprism_s2j', 0, [0.5] * 12)
    msgs = []
    assert accept_s2j(load_runs([tmp_path / 'log'], verbose=False), [0, 1, 2, 3, 4], 12, out=msgs.append) is None
    assert any(m.startswith('REFUSED: MISSING') for m in msgs)


def test_confirmation_uses_fresh_seeds_only(tmp_path):
    sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
    sys.path.insert(0, str(REPO / 'tests'))
    import significance as S
    from cp10_runs import load_runs
    from test_cp10_diagnosis import _run
    for k in range(10):
        _run(tmp_path, 'main', 'fedhello', k, [0.40] * 12)
        _run(tmp_path, 'main', 'fedprism_s2j', k, [0.40 + (0.05 if k >= 5 else -0.05)] * 12)
    by = S.by_setting_of(load_runs([tmp_path / 'log'], verbose=False), S.CONFIRMATION_SEEDS)
    assert {k for R in by.values() for _, k in R} == {5, 6, 7, 8, 9}
    labels = S.comparisons(by, 'fedprism_s2j')
    assert labels[0] == ('PRIMARY', 'fedprism_s2j', 'fedhello')
