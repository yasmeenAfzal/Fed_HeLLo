"""CP-10d 0017: 3-round smoke setting `prism_d_smoke` for FedPRISM-D (sweep_E5 arms, round 3).

test_prism_d_smoke_configs     fast, everywhere: every smoke arm is its sweep_E5 arm with round 3 (and the last-3
                               test rounds), drift on, tau 5, and the D / SCAFFOLD flags on the right base.
test_prism_d_smoke_three_rounds  3 rounds of two arms through main.py on a tiny setup (CPU), like
                               tests/test_repro_audit_smoke.py; needs FEDPRISM_CAPTURE_WRAPPER or FEDPRISM_SMOKE_MAINPY=1.
On Aoraki the GPU smoke is SETTING=prism_d_smoke with scripts/sbatch/submit_cp10.sh.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mmengine.config import Config

REPO = Path(__file__).resolve().parents[1]
ARMS = ['fedhello', 'fedprism', 'fedprism_s2b', 'fedprism_d_b05', 'fedprism_s2b_d_b05', 'fedprism_scaffold',
        'fedprism_s2b_scaffold']


def cfg(setting, arm):
    return Config.fromfile(str(REPO / f'config/experiments/fedprism_cp10/{setting}/cp10_{arm}.yaml')).to_dict()


def test_prism_d_smoke_configs():
    for a in ARMS:
        s, b = cfg('prism_d_smoke', a), cfg('sweep_E5', a)
        assert {k for k in set(s) | set(b) if s.get(k) != b.get(k)} == {'round', 'prism_eval_test_last'}
        assert s['round'] == 3 and s['tau'] == 5 and s['prism_drift'] is True
    assert cfg('prism_d_smoke', 'fedprism_s2b_d_b05')['prism_stage2'] == 's2b'
    assert cfg('prism_d_smoke', 'fedprism_d_b05')['prism_stage2'] == 's2'
    assert cfg('prism_d_smoke', 'fedprism_d_b05')['prism_d_mode'] == 'mime'
    assert cfg('prism_d_smoke', 'fedprism_s2b_scaffold')['prism_d_mode'] == 'scaffold'


TINY = "num_users = 10\nnum_selected_users = 4\nbatch_size = 8\nprism_val_holdout = 500\ntau = 1\n"


@pytest.mark.skipif(not (os.environ.get('FEDPRISM_CAPTURE_WRAPPER') or os.environ.get('FEDPRISM_SMOKE_MAINPY')),
                    reason='needs the offline tiny wrapper or FEDPRISM_SMOKE_MAINPY=1')
@pytest.mark.parametrize('arm', ['fedprism_s2b_d_b05', 'fedprism_scaffold'])
def test_prism_d_smoke_three_rounds(tmp_path, arm):
    src = REPO / f'config/experiments/fedprism_cp10/prism_d_smoke/cp10_{arm}.yaml'
    conf = tmp_path / f'smoke_{arm}.py'
    conf.write_text(f"_base_ = ['{src}']\n" + TINY)     # tau 1 on CPU only, to keep the test short
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [str(REPO / 'main.py'), '--config_name', str(conf),
                                                               '--seed', '0']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(REPO) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    p = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    d = next(tmp_path.glob('**/prism*/rounds.jsonl')).parent
    rounds = [json.loads(x) for x in (d / 'rounds.jsonl').read_text().splitlines()]
    assert len(rounds) == 3 and all(r['prism_d']['mode'] in ('mime', 'scaffold') for r in rounds)
    drift = [json.loads(x) for x in (d / 'drift.jsonl').read_text().splitlines()]
    assert len(drift) == 3 and all(r['global_drift']['one_minus_cos'] is not None for r in drift)
    if arm.endswith('d_b05'):
        assert rounds[1]['prism_d']['bytes_down_extra'] > 0 and rounds[2]['prism_d']['cos_prev_dir']
