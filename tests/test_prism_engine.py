"""CP-8 engine smoke test on the tiny config: the four CP-10 arms run end to end (4 rounds) and keep the
invariants CP-10 relies on. Each arm runs through tests/golden/capture.py (same seed, same data)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
ARMS = ['fedprism', 'fedprism_nokalman', 'fedhello', 'fedhello_fedavgm']


@pytest.fixture(scope='module')
def arms(tmp_path_factory):
    import torch
    prec = 'fp16' if torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES', None) != '' else 'no'
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    res = {}
    for arm in ARMS:
        out = tmp_path_factory.mktemp(arm) / 'cap'
        cmd = [sys.executable] + ([wrapper] if wrapper else []) + [
            str(REPO / 'tests' / 'golden' / 'capture.py'), '--engine', 'fedprism', '--precision', prec,
            '--config_name', f'experiments/golden/tiny_arm_{arm}.yaml', '--out', str(out)]
        subprocess.run(cmd, cwd=str(REPO), check=True)
        cap = json.loads(Path(str(out) + '.json').read_text())
        logdir = Path(str(out) + '_run') / 'log' / 'prism'
        logs = {n: [json.loads(x) for x in (logdir / n).read_text().splitlines()]
                for n in ('rounds.jsonl', 'layers.jsonl', 'eval.jsonl')}
        res[arm] = (cap, logs)
        keep = os.environ.get('FEDPRISM_KEEP_LOGS')   # the step-3 sbatch keeps the logs for the overhead summary
        if keep:
            import shutil
            shutil.copytree(str(logdir), str(Path(keep) / arm), dirs_exist_ok=True)
    return res


def test_same_clients_every_round(arms):
    sel = {a: [r['selected'] for r in arms[a][1]['rounds.jsonl']] for a in ARMS}
    for a in ARMS[1:]:
        assert sel[a] == sel[ARMS[0]], a


def test_same_torch_stream_every_round(arms):
    # Paired comparison: the four arms must also share the data order and dropout masks, i.e. the torch RNG
    # state when training starts, even though only the Fed-HeLLo arms run the FIM.
    for name in ('torch_cpu', 'torch_cuda'):
        ref = arms[ARMS[0]][0]['rounds']
        for a in ARMS[1:]:
            cap = arms[a][0]['rounds']
            for t in ref:
                assert ref[t]['rng_after_selection'].get(name) == cap[t]['rng_after_selection'].get(name), (a, t, name)


def test_budgets_respected_and_no_frozen_uploads(arms):
    for a in ARMS:
        cap, logs = arms[a]
        budgets = {0: 6, 1: 9, 2: 12}
        for rec in logs['layers.jsonl']:
            assert rec['zero_delta_contributors'] == 0, (a, rec)   # fix_freeze_match on: no frozen-but-uploaded layer
        for t, r in cap['rounds'].items():
            for i, nwl in zip(r['selected'], r['no_weight_lora']):
                assert 12 - len(nwl) in budgets.values(), (a, t, i, nwl)


def test_finite_and_logged(arms):
    for a in ARMS:
        _, logs = arms[a]
        assert len(logs['rounds.jsonl']) == 4 and len(logs['eval.jsonl']) == 4
        assert len(logs['layers.jsonl']) == 4 * 12
        for r in logs['rounds.jsonl']:
            assert np.isfinite(r['train_loss']) and r['times_s']['round'] > 0
        for e in logs['eval.jsonl']:
            assert 0.0 <= e['test_acc'] <= 1.0


def test_prism_arms_use_debiasing_and_kalman(arms):
    lam = [rec['lambda'] for rec in arms['fedprism'][1]['layers.jsonl'] if rec['lambda'] is not None]
    K = [rec['K'] for rec in arms['fedprism'][1]['layers.jsonl'] if rec['K'] is not None]
    assert lam and all(0.0 <= x <= 1.0 for x in lam)
    assert K and all(0.2 - 1e-12 <= x <= 1.0 for x in K)
    assert all(rec['K'] is None for rec in arms['fedprism_nokalman'][1]['layers.jsonl'])
    assert all(rec['lambda'] in (0.0, None) for rec in arms['fedhello'][1]['layers.jsonl'])


def test_fix_lr_decay_applied(arms):
    lrs = [r['lr'] for r in arms['fedhello'][1]['rounds.jsonl']]
    assert np.allclose(lrs, [0.01 * 0.99 ** (t + 1) for t in range(4)])


def test_fedavgm_differs_only_by_server_step(arms):
    a, b = arms['fedhello'][0], arms['fedhello_fedavgm'][0]
    # global_sha is the aggregator output, recorded before the server step. Round 0: v_0 = delta_0,
    # so both arms reach the same model. Round 1 aggregates from that same model, so it matches too.
    # The momentum term m*v_0 first changes the model after round 1, so round 2 must differ.
    assert a['rounds']['0']['global_sha'] == b['rounds']['0']['global_sha']
    assert a['rounds']['1']['global_sha'] == b['rounds']['1']['global_sha']
    assert a['rounds']['2']['global_sha'] != b['rounds']['2']['global_sha']
