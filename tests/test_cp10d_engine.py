"""CP-10d engine checks on the tiny config (CPU): prism_eval_stats changes nothing but the extra statistics, and
server_step = 1 is the identity, and server_step != 1 leaves round 0's aggregate alone and changes the trajectory
from round 1 on (capture records the aggregate before the server step)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


def run(tmp, cfg):
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    out = tmp / cfg
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [
        str(REPO / 'tests' / 'golden' / 'capture.py'), '--engine', 'fedprism', '--precision', 'no',
        '--config_name', f'experiments/golden/{cfg}.yaml', '--out', str(out)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    subprocess.run(cmd, cwd=str(REPO), check=True, env=env)
    logdir = Path(str(out) + '_run') / 'log' / 'prism'
    logs = {n: [json.loads(x) for x in (logdir / n).read_text().splitlines()] for n in ('rounds.jsonl', 'eval.jsonl')}
    return json.loads(Path(str(out) + '.json').read_text()), logs, torch.load(str(out) + '_tensors.pt')


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('cp10d')
    names = ['tiny_arm_fedprism', 'tiny_arm_fedprism_evalstats', 'tiny_arm_fedprism_nokalman',
             'tiny_arm_fedprism_nokalman_step1', 'tiny_arm_fedprism_nokalman_step05']
    return {n: run(tmp, n) for n in names}


def test_eval_stats_change_nothing_else(runs):
    a, b = runs['tiny_arm_fedprism'], runs['tiny_arm_fedprism_evalstats']
    for t in a[0]['rounds']:
        assert a[0]['rounds'][t]['global_sha'] == b[0]['rounds'][t]['global_sha']
        assert a[0]['rounds'][t]['losses'] == b[0]['rounds'][t]['losses']
    assert [e['test_acc'] for e in a[1]['eval.jsonl']] == [e['test_acc'] for e in b[1]['eval.jsonl']]
    for e in b[1]['eval.jsonl']:
        s = e['test_stats']
        assert 1 <= s['n_classes_pred'] <= 100 and s['entropy'] >= 0 and s['logit_norm'] > 0
    assert all(e['test_stats'] is None for e in a[1]['eval.jsonl'])


def test_server_step_one_is_identity(runs):
    a, b = runs['tiny_arm_fedprism_nokalman'], runs['tiny_arm_fedprism_nokalman_step1']
    for t in a[0]['rounds']:
        assert a[0]['rounds'][t]['global_sha'] == b[0]['rounds'][t]['global_sha']


def test_server_step_changes_trajectory_from_round1(runs):
    full, half = runs['tiny_arm_fedprism_nokalman'][2], runs['tiny_arm_fedprism_nokalman_step05'][2]
    assert all(torch.equal(full['0'][k], half['0'][k]) for k in full['0'])
    assert any(not torch.equal(full['1'][k], half['1'][k]) for k in full['1'] if 'lora' in k)


@pytest.fixture(scope='module')
def sched(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('cp10d_sched')
    return {n: run(tmp, n) for n in ['tiny_arm_fedprism_iso_every', 'tiny_arm_fedprism_iso_sparse',
                                      'tiny_arm_fedprism_noiso_sparse']}


def test_sparse_eval_with_isolation_leaves_training_unchanged(sched):
    a, b = sched['tiny_arm_fedprism_iso_every'], sched['tiny_arm_fedprism_iso_sparse']
    for t in a[0]['rounds']:
        assert a[0]['rounds'][t]['global_sha'] == b[0]['rounds'][t]['global_sha'], t
        assert a[0]['rounds'][t]['losses'] == b[0]['rounds'][t]['losses'], t
    ta = [e['test_acc'] for e in a[1]['eval.jsonl']]
    tb = [e['test_acc'] for e in b[1]['eval.jsonl']]
    assert tb[0] is None and tb[2] is None and tb[1] == ta[1] and tb[3] == ta[3]


def test_sparse_eval_without_isolation_moves_the_rng(sched):
    # Documents why isolation is required: skipping an evaluation skips a DataLoader seed draw.
    a, c = sched['tiny_arm_fedprism_iso_every'], sched['tiny_arm_fedprism_noiso_sparse']
    assert any(a[0]['rounds'][t]['rng_after_selection'] != c[0]['rounds'][t]['rng_after_selection']
               for t in a[0]['rounds'])
