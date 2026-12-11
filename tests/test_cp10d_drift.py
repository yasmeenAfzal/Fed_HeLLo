"""CP-10d 0008: drift metrics (utils/drift.py) and the aggregate_head flag. Unit checks of the low-rank algebra,
plus engine runs on the tiny config (CPU): drift on changes nothing in training; aggregate_head changes the head."""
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
from utils.drift import LowRank, compare, delta, dense, inner, pairwise_dispersion  # noqa: E402


def _lr(rng, d=7, r=3):
    return LowRank(torch.from_numpy(rng.standard_normal((d, r))), torch.from_numpy(rng.standard_normal((r, d))))


def test_lowrank_algebra_matches_dense():
    rng = np.random.default_rng(0)
    x, y = _lr(rng), _lr(rng, r=5)
    assert inner(x, y) == pytest.approx(float((dense(x) * dense(y)).sum()))
    new = {(0, 'query'): (torch.randn(7, 2, dtype=torch.float64), torch.randn(2, 7, dtype=torch.float64))}
    old = {(0, 'query'): (torch.randn(7, 2, dtype=torch.float64), torch.randn(2, 7, dtype=torch.float64))}
    d = delta(new, old, 0.5)[(0, 'query')]
    ref = 0.5 * (new[(0, 'query')][0] @ new[(0, 'query')][1] - old[(0, 'query')][0] @ old[(0, 'query')][1])
    assert torch.allclose(dense(d), ref)
    c, o = {(0, 'q'): x}, {(0, 'q'): y}
    rel, cos, nc, no = compare(c, o, [(0, 'q')])
    D = dense(x) - dense(y)
    assert rel == pytest.approx(float(D.norm() / dense(y).norm()))
    assert cos == pytest.approx(float((dense(x) * dense(y)).sum() / (dense(x).norm() * dense(y).norm())))


def test_pairwise_dispersion():
    rng = np.random.default_rng(1)
    x = _lr(rng)
    same = [{(0, 'q'): x}, {(0, 'q'): LowRank(2 * x.U, x.V)}]
    assert pairwise_dispersion(same, [(0, 'q')]) == pytest.approx(0.0, abs=1e-12)
    opp = [{(0, 'q'): x}, {(0, 'q'): LowRank(-x.U, x.V)}]
    assert pairwise_dispersion(opp, [(0, 'q')]) == pytest.approx(2.0)
    zero = {(0, 'q'): LowRank(torch.zeros(7, 1, dtype=torch.float64), torch.zeros(1, 7, dtype=torch.float64))}
    assert pairwise_dispersion([same[0], zero], [(0, 'q')]) is None


def run(tmp, cfg):
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    out = tmp / cfg
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [
        str(REPO / 'tests' / 'golden' / 'capture.py'), '--engine', 'fedprism', '--precision', 'no',
        '--config_name', f'experiments/golden/{cfg}.yaml', '--out', str(out)]
    subprocess.run(cmd, cwd=str(REPO), check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    logdir = Path(str(out) + '_run') / 'log' / 'prism'
    logs = {n: [json.loads(x) for x in (logdir / n).read_text().splitlines()]
            for n in ('rounds.jsonl', 'drift.jsonl') if (logdir / n).exists()}
    return json.loads(Path(str(out) + '.json').read_text()), logs, torch.load(str(out) + '_tensors.pt'), logdir


@pytest.fixture(scope='module')
def eng(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('cp10d_drift')
    return {n: run(tmp, n) for n in ['tiny_arm_fedprism', 'tiny_arm_fedprism_tau2', 'tiny_arm_fedprism_drift',
                                     'tiny_arm_fedprism_headagg', 'tiny_arm_fedhello', 'tiny_arm_fedhello_headagg']}


def test_drift_changes_nothing_in_training(eng):
    a, b = eng['tiny_arm_fedprism_tau2'], eng['tiny_arm_fedprism_drift']
    for t in a[0]['rounds']:
        assert a[0]['rounds'][t]['global_sha'] == b[0]['rounds'][t]['global_sha'], t
        assert a[0]['rounds'][t]['losses'] == b[0]['rounds'][t]['losses'], t
    assert 'drift.jsonl' not in a[1]


def test_drift_log_contents(eng):
    _, logs, _, logdir = eng['tiny_arm_fedprism_drift']
    rows = logs['drift.jsonl']
    assert [r['round'] for r in rows] == [r['round'] for r in logs['rounds.jsonl']]
    for r in rows:
        assert len(r['clients']) >= 1
        for c in r['clients']:
            assert len(c['epochs']) == 2                                       # tau = 2: one entry per local epoch
            for e in c['epochs']:
                assert e['rel_drift_all'] is not None and e['rel_drift_all'] >= 0 and e['norm_oracle'] > 0
                assert -1 - 1e-9 <= e['cos_all'] <= 1 + 1e-9
        g = r['global_drift']
        assert 0 <= g['one_minus_cos'] <= 2 + 1e-9 and g['rel_err'] >= 0
        assert r['agg_err']['rel_err'] >= 0
        assert set(r['dispersion']) == {str(j) for j in range(12)}
        assert all(v is None or 0 <= v <= 2 + 1e-9 for v in r['oracle_dispersion'].values())
    saved = torch.load(str(logdir / 'drift_dw' / 'r1.pt'))
    assert len(saved['clients'][0]['client_dW']) == 2 and len(saved['clients'][0]['oracle_dW']) == 2
    assert not (logdir / 'drift_dw' / 'r0.pt').exists()


@pytest.mark.parametrize('arm', ['tiny_arm_fedprism', 'tiny_arm_fedhello'])
def test_aggregate_head(eng, arm):
    off, on = eng[arm], eng[arm.replace('tiny_arm_fedprism', 'tiny_arm_fedprism_headagg')
                                .replace('tiny_arm_fedhello', 'tiny_arm_fedhello_headagg')]
    assert all(r['head_change_norm'] == 0.0 for r in off[1]['rounds.jsonl'])
    assert all(r['head_change_norm'] > 0.0 and r['aggregate_head'] for r in on[1]['rounds.jsonl'])
    assert all(r['bytes_up'] > s['bytes_up'] for r, s in zip(on[1]['rounds.jsonl'], off[1]['rounds.jsonl']))
    t0 = sorted(off[0]['rounds'])[0]
    assert off[0]['rounds'][t0]['losses'] == on[0]['rounds'][t0]['losses']      # same round-0 training
    lora0 = [k for k in off[2]['0'] if 'lora' in k]
    assert all(torch.equal(off[2]['0'][k], on[2]['0'][k]) for k in lora0)      # LoRA aggregate of round 0 unchanged
    t1 = sorted(off[0]['rounds'])[1]                                             # (capture records the LoRA aggregate
    assert off[0]['rounds'][t1]['losses'] != on[0]['rounds'][t1]['losses']      # before the head step) the aggregated
                                                                                 # head changes round-1 training


def test_plot_drift_script(eng, tmp_path):
    import shutil
    src = eng['tiny_arm_fedprism_drift'][3] / 'drift.jsonl'
    for E in (1, 5):
        for arm in ('fedhello', 'fedprism_s1'):
            d = (tmp_path / 'log/cifar100/m/fedprism/experiments/fedprism_cp10' / f'sweep_E{E}'
                 / f'cp10_{arm}_2026-12-11_12-00-00' / 'prism')
            d.mkdir(parents=True)
            shutil.copy(src, d / 'drift.jsonl')
            (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': 0, 'round': 4}, 'gpu': None}))
            (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t}) + '\n' for t in range(4)))
    out = subprocess.run([sys.executable, str(REPO / 'scripts/analysis/plot_drift.py'), str(tmp_path / 'log'),
                          '--out', str(tmp_path / 'plots')], check=True, capture_output=True, text=True).stdout
    assert len([x for x in out.splitlines() if x.startswith('base')]) == 4
    for f in ('global_drift_vs_round.png', 'drift_vs_E.png', 'epoch_curve.png'):
        assert (tmp_path / 'plots' / f).exists()
