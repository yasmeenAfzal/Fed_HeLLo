"""CP-10d 0013: the reproduction-audit arms must run through main.py's own dispatch (0011's rung A did not:
method ffm_fedavg_depthffm_fim -> NameError metric_keys, job 6825536).

test_repro_audit_configs_dispatch   fast, everywhere: every repro_audit / repro_audit_smoke arm resolves to a
                                    method + model_heterogeneity that main.py dispatches; rung A is the original
                                    engine with the paper config unchanged.
test_repro_audit_arm_one_round      1 round of every smoke arm through main.py (a subprocess), on a tiny setup:
                                    10 clients, 4 per round, batch 8 (and a 500-image hold-out for rung E). Runs
                                    only with FEDPRISM_CAPTURE_WRAPPER (offline tiny model and data) or
                                    FEDPRISM_SMOKE_MAINPY=1 (real model and data; slow on CPU). On Aoraki the GPU
                                    smoke is SETTING=repro_audit_smoke with scripts/sbatch/submit_cp10.sh.
"""
import os
from fractions import Fraction
import subprocess
import sys
from pathlib import Path

import pytest
from mmengine.config import Config

REPO = Path(__file__).resolve().parents[1]
ARMS = ['paper_a_original', 'paper_b_engine', 'paper_c_private', 'paper_d_freezefix', 'paper_e_holdout']
PAPER = REPO / 'config/experiments/cifar100_vit_lora/depthffm_fim/' \
    'image_cifar100_vit_fedavg_depthffm_fim-6_9_12-bone_noniid-pat_10_dir-noprior-s50-e50.yaml'
DISPATCH = {('ffm_fedavg', 'depthfl'), ('ffm_fedavg', 'depthffm'), ('ffm_fedavg', 'depthffm_fim')}


def cfg(setting, arm):
    return Config.fromfile(str(REPO / f'config/experiments/fedprism_cp10/{setting}/cp10_{arm}.yaml'))


@pytest.mark.parametrize('setting', ['repro_audit', 'repro_audit_smoke'])
def test_repro_audit_configs_dispatch(setting):
    paper = Config.fromfile(str(PAPER))
    for arm in ARMS:
        c = cfg(setting, arm)
        assert c.method == 'fedprism' or (c.method, c.model_heterogeneity) in DISPATCH, (arm, c.method)
        assert c.round == (1 if setting == 'repro_audit_smoke' else 500)
        assert [Fraction(str(g)) for g in c.heterogeneous_group] == [Fraction(6, 10), Fraction(3, 10), Fraction(1, 10)]
    a = cfg('repro_audit', 'paper_a_original')
    assert (a.method, a.model_heterogeneity) == ('ffm_fedavg', 'depthffm_fim')
    skip = {'round', 'heterogeneous_group'}           # the two declared protocol changes (paper: 500 rounds, 6:3:1)
    for k, v in paper.to_dict().items():
        if k not in skip:
            assert a.get(k) == v, k
    assert not any(k.startswith('prism_') or k.startswith('fix_') for k in a.to_dict())


TINY = "num_users = 10\nnum_selected_users = 4\nbatch_size = 8\n"


@pytest.mark.skipif(not (os.environ.get('FEDPRISM_CAPTURE_WRAPPER') or os.environ.get('FEDPRISM_SMOKE_MAINPY')),
                    reason='needs the offline tiny wrapper or FEDPRISM_SMOKE_MAINPY=1')
@pytest.mark.parametrize('arm', ARMS)
def test_repro_audit_arm_one_round(tmp_path, arm):
    src = REPO / f'config/experiments/fedprism_cp10/repro_audit_smoke/cp10_{arm}.yaml'
    extra = 'prism_val_holdout = 500\n' if arm == 'paper_e_holdout' else ''
    conf = tmp_path / f'smoke_{arm}.py'
    conf.write_text(f"_base_ = ['{src}']\n" + TINY + extra)
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [str(REPO / 'main.py'), '--config_name', str(conf),
                                                               '--seed', '0']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(REPO) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    # main.py joins config/ with an absolute --config_name -> that path; the run's log dir is created next to it
    p = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    logs = list(tmp_path.glob('**/exp_log.txt'))
    assert len(logs) == 1
    text = logs[0].read_text()
    if arm == 'paper_a_original':
        sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
        from repro_audit import parse_exp_log
        acc, best = parse_exp_log(logs[0])
        assert list(acc) == [0] and best is not None, text[-2000:]      # one round, test evaluated
    else:
        assert list(tmp_path.glob('**/prism*/eval.jsonl')), text[-2000:]
