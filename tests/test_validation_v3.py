"""V3 (docs/VALIDATION.md): the project's server step (prism_average_lora + PrismLayerState, S2) against the
independent numpy reference validation/reference_server_step.py, on dumped rounds.

test_v3_synthetic_rounds_match_reference   20 synthetic rounds with temporally correlated updates (the gate opens),
                                           partial uploads, empty layers, per-tier sigma; single-step and chained.
test_v3_negative_control                   the comparison fails when the reference uses a different Q rate (rho).
test_v3_tiny_engine_rounds                 4 rounds of the tiny engine (CPU wrapper) with dumps.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'validation'))
sys.path.insert(0, str(REPO / 'validation'))


def _key(j, mod, f):
    return f'base_model.model.vit.encoder.layer.{j}.attention.attention.{mod}.lora_{f}.default.weight'


def _synthetic(dump_dir, rounds=20, l=4, s=6, seed=0, monkeypatch=None):
    from algorithms.solver.global_aggregator import PrismServerState, prism_average_lora
    rng = np.random.default_rng(seed)
    shapes = {'A': (3, 8), 'B': (8, 3)}
    g = {_key(j, m, f): torch.zeros(shapes[f]) for j in range(l) for m in ('query', 'value') for f in ('A', 'B')}
    state = PrismServerState(g, mode='adaptive', kalman=True, weighting='uniform', stage2='s2')
    drift = {k: torch.from_numpy(rng.standard_normal(v.shape)).float() for k, v in g.items()}
    os.environ['FEDPRISM_DUMP_DIR'] = str(dump_dir)
    os.environ['FEDPRISM_DUMP_ROUNDS'] = ','.join(map(str, range(rounds)))
    gates = 0
    try:
        for t in range(rounds):
            ups, meta = [], []
            for i in range(s):
                tier = i % 3
                pi = np.clip(rng.uniform(0.2, 1.0, l), 0.05, 1.0)
                trained = [j for j in range(l) if rng.random() < pi[j]] if t != 3 else []   # round 3: no uploads
                u = {}
                for j in trained:
                    if j == l - 1 and t % 2:          # the last layer gets no contributor every other round
                        continue
                    for m in ('query', 'value'):
                        for f in ('A', 'B'):
                            k = _key(j, m, f)
                            u[k] = 0.1 * drift[k] + 0.05 * (1 + tier) * torch.randn(drift[k].shape)
                ups.append(u)
                meta.append({'n': int(rng.integers(20, 200)), 'pi': pi, 'tier': tier, 'lr': 0.01, 'steps': 10})
            g, diag = prism_average_lora(None, g, ups, meta, state, round_=t)
            gates += sum(bool(d.get('s2_gate')) for d in diag.values())
    finally:
        os.environ.pop('FEDPRISM_DUMP_DIR', None)
        os.environ.pop('FEDPRISM_DUMP_ROUNDS', None)
    return gates


def _run_compare(dump_dir, *extra):
    p = subprocess.run([sys.executable, str(REPO / 'scripts/validation/v3_compare.py'), str(dump_dir), *extra],
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_v3_synthetic_rounds_match_reference(tmp_path):
    gates = _synthetic(tmp_path / 'dump')
    assert gates > 0, 'the synthetic sequence must open the gate in some layer-rounds'
    rc, out = _run_compare(tmp_path / 'dump')
    assert rc == 0, out
    assert out.count('PASS') >= 40


def test_v3_negative_control(tmp_path):
    import torch as _t
    from v3_compare import compare
    _synthetic(tmp_path / 'dump', rounds=12)
    d = _t.load(sorted((tmp_path / 'dump').glob('*.pt'))[-1])
    d['cfg'] = dict(d['cfg'], rho=0.5)
    msgs = []
    ok, _ = compare(d, d['states_before'], 1e-6, msgs.append, 'single')
    assert not ok and any('FAIL' in m for m in msgs)


@pytest.mark.skipif(not os.environ.get('FEDPRISM_CAPTURE_WRAPPER'), reason='needs the offline tiny wrapper')
def test_v3_tiny_engine_rounds(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', FEDPRISM_DUMP_DIR=str(tmp_path / 'dump'),
               FEDPRISM_DUMP_ROUNDS='0,1,2,3')
    cmd = [sys.executable, os.environ['FEDPRISM_CAPTURE_WRAPPER'], str(REPO / 'tests/golden/capture.py'),
           '--engine', 'fedprism', '--precision', 'no', '--config_name', 'experiments/golden/tiny_arm_fedprism_s2.yaml',
           '--out', str(tmp_path / 'cap')]
    subprocess.run(cmd, cwd=str(REPO), check=True, env=env, capture_output=True)
    rc, out = _run_compare(tmp_path / 'dump')
    assert rc == 0, out
