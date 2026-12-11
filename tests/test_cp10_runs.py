"""CPU unit tests for the CP-10 run discovery (scripts/analysis/cp10_runs.py)."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'analysis'))
from cp10_runs import describe, discover, load_runs  # noqa: E402


def make_run(root, setting, arm, seed, n_rounds, expected, tag='job1_0_seed0', gpu='NVIDIA L40S'):
    sub = f'{setting}/' if setting else ''
    d = root / 'log/cifar100/m/fedprism/experiments/fedprism_cp10' / f'{sub}cp10_{arm}_2026-12-10_12-00-0{seed}' / f'prism_{tag}'
    d.mkdir(parents=True)
    (d / 'run_manifest.json').write_text(json.dumps({'config': {'seed': seed, 'round': expected}, 'gpu': gpu,
                                                     'slurm_job_id': '42', 'start_time': f'2026-12-10T12:00:0{seed}'}))
    (d / 'rounds.jsonl').write_text(''.join(json.dumps({'round': t, 'selected': [1], 'times_s': {'round': 1.0}}) + '\n'
                                            for t in range(n_rounds)) + '{"round": 9, "trunc')
    return d


def test_discovery_from_any_level_and_links(tmp_path):
    a = make_run(tmp_path, 'main', 'fedprism', 0, 5, 5)
    b = make_run(tmp_path, 'diag_main', 'fedprism_nokalman', 1, 3, 30)
    old = make_run(tmp_path, None, 'fedhello', 0, 4, None)
    links = tmp_path / 'log/cp10_42_seed0/main'
    links.mkdir(parents=True)
    os.symlink(a, links / 'fedprism')
    for paths in ([tmp_path / 'log'], [a, b, old], [links.parent, tmp_path / 'log/cifar100']):
        found = discover(paths)
        assert len(found) == len(set(found))
    runs = load_runs([tmp_path / 'log'], verbose=False)
    assert set(runs) == {('main', 'fedprism', 0), ('diag_main', 'fedprism_nokalman', 1), ('main_noholdout', 'fedhello', 0)}
    assert runs[('main', 'fedprism', 0)]['complete'] and runs[('main', 'fedprism', 0)]['n_rounds'] == 5
    assert not runs[('diag_main', 'fedprism_nokalman', 1)]['complete']
    assert runs[('main_noholdout', 'fedhello', 0)]['expected_rounds'] is None


def test_memcheck_runs_skipped(tmp_path):
    d = make_run(tmp_path, '_memcheck_1_0', 'fedprism', 0, 2, 2)
    assert describe(d) is None
