"""CP-10d 0019: scripts/analysis/drift_sweep.py (arms per selected base / beta, descriptive report on fake logs),
and every sweep arm config exists with drift on and the same fix flags."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from mmengine.config import Config

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
sys.path.insert(0, str(REPO / 'tests'))
from cp10_runs import load_runs  # noqa: E402
from drift_sweep import ES, answers, arm_names, collect  # noqa: E402
from test_cp10_diagnosis import _run  # noqa: E402


def test_arm_names_follow_the_selection():
    assert [a for a, _, _ in arm_names('s2', '05')] == ['fedhello', 'fedhera_m1', 'fedprism', 'fedprism_d_b05']
    assert [c for _, c, _ in arm_names('s2', '05')][2] == 'fedprism_s2'
    assert [a for a, _, _ in arm_names('s2b', '075', True)] == ['fedhello', 'fedhera_m1', 'fedprism_s2b',
                                                               'fedprism_s2b_d_b075', 'fedhera_prismagg_s2b_m1']
    with pytest.raises(ValueError):
        arm_names('s2c', '05')


@pytest.mark.parametrize('base', ['s2', 's2b', 's2j'])
def test_every_sweep_arm_exists_with_drift_and_shared_fix_flags(base):
    for E in ES:
        ref = Config.fromfile(str(REPO / f'config/experiments/fedprism_cp10/sweep_E{E}/cp10_fedhello.yaml')).to_dict()
        for b in ('025', '05', '075', '09'):
            for a, _, _ in arm_names(base, b, True):
                c = Config.fromfile(str(REPO / f'config/experiments/fedprism_cp10/sweep_E{E}/cp10_{a}.yaml')).to_dict()
                assert c['tau'] == E and c['prism_drift'] is True
                for k in [k for k in ref if k.startswith('fix_')] + ['prism_schedule', 'round', 'prism_val_holdout',
                                                                     'aggregate_head', 'local_lr', 'prism_drift_rank']:
                    assert c.get(k) == ref.get(k), (E, a, k)


def test_report_on_fake_logs(tmp_path):
    def add(E, arm, val, gd, agg):
        d = _run(tmp_path, f'sweep_E{E}', arm, 0, val)
        (d / 'drift.jsonl').write_text(''.join(json.dumps({
            'round': t, 'global_drift': {'one_minus_cos': gd, 'rel_err': 2 * gd}, 'agg_err': {'rel_err': agg},
            'mean_rel_drift_trained': 0.9, 'mean_rel_drift_all': 0.95, 'mean_dispersion': 0.5}) + '\n'
            for t in range(len(val))))
    for i, E in enumerate(ES):
        add(E, 'fedhello', [0.40] * 12, 0.30 + 0.05 * i, 0.1)
        add(E, 'fedhera_m1', [0.38] * 12, 0.35 - 0.01 * i, 0.2)
        add(E, 'fedprism_s2b', [0.42] * 12, 0.25 + 0.04 * i, 0.1)
        if E != 7:
            add(E, 'fedprism_s2b_d_b05', [0.43] * 12, 0.20, 0.1)
    R = load_runs([tmp_path / 'log'], verbose=False)
    data, missing = collect(R, 's2b', '05', [0])
    assert missing == [(7, 'fedprism_s2b_d_b05', 0, 'missing')]
    assert abs(data[(3, 'FedPRISM', 0)]['g_1mcos'] - 0.29) < 1e-9 and abs(data[(1, 'FedHera', 0)]['agg_rel'] - 0.2) < 1e-9
    lines = answers(data, ['fedhello', 'FedHera', 'FedPRISM', 'FedPRISM-D'], [0])
    txt = '\n'.join(lines)
    assert 'fedhello           0.3000 0.3500 0.4000 0.4500  non-decreasing in E: yes' in txt
    assert 'FedHera            0.3500 0.3400 0.3300 0.3200  non-decreasing in E: no' in txt
    assert 'FedPRISM-D         incomplete' in txt
    assert 'E1: FedPRISM-D 0.4300 > FedPRISM 0.4200 > fedhello 0.4000 > FedHera 0.3800' in txt
    assert 'FedHera            E1:not lower' in txt
    p = subprocess.run([sys.executable, str(REPO / 'scripts/analysis/drift_sweep.py'), 'report', str(tmp_path / 'log'),
                        '--base', 's2b', '--beta', '05'], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert 'MISSING: sweep_E7 fedprism_s2b_d_b05 seed 0 (missing)' in p.stdout and 'no significance' in p.stdout
    p = subprocess.run([sys.executable, str(REPO / 'scripts/analysis/drift_sweep.py'), 'arms', '--base', 's2',
                        '--beta', '09'], capture_output=True, text=True)
    assert 'sweep_E1:0 sweep_E3:0 sweep_E5:0 sweep_E7:0 --arms fedhello:fedhera_m1:fedprism:fedprism_d_b09 --pack --measured log/ --models L40S' in p.stdout
