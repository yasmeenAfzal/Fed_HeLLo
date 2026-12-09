"""CP-8 equivalence: the FedPRISM engine with every FedPRISM component and fix flag off
(config/experiments/golden/image_cifar100_vit_fedprism-equiv_tiny_pat10.yaml) must reproduce the golden
Fed-HeLLo bone run EXACTLY: same partition, allocations, FIM, sampled clients, losses, RNG-state hashes and
SHA-256 of every aggregated tensor. On CPU every field is compared exactly. On GPU the decision fields
(allocation, FIM clusters, selection, RNG states) are exact and the floats (FIM values, losses, accuracy,
aggregated tensors) use the CP-1 GPU regression tolerance, atol 1e-6; the test prints how many rounds were
bit-identical. Needs tests/golden/fedhello_bone_gpu_tensors.pt on GPU (restore it from the golden backup).

Run:  python -m pytest -q tests/test_equivalence.py            (device chosen automatically)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO / 'tests' / 'golden'
EQUIV_CONFIG = 'experiments/golden/image_cifar100_vit_fedprism-equiv_tiny_pat10.yaml'


def _which():
    forced = os.environ.get('FEDPRISM_GOLDEN')
    if forced:
        return forced
    import torch
    return 'gpu' if torch.cuda.is_available() else 'cpu'


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    which = _which()
    golden = GOLDEN_DIR / f'fedhello_bone_{which}'
    if not Path(str(golden) + '.json').exists():
        msg = f'no golden {golden}.json (run the CP-1 capture first)'
        if os.environ.get('FEDPRISM_GOLDEN'):
            pytest.fail(msg)   # a requested comparison must never pass by skipping
        pytest.skip(msg)
    g = json.loads(Path(str(golden) + '.json').read_text())
    out = tmp_path_factory.mktemp('equiv') / f'fedprism_{which}'
    env = dict(os.environ)
    if which == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [
        str(GOLDEN_DIR / 'capture.py'), '--engine', 'fedprism', '--config_name', EQUIV_CONFIG,
        '--seed', str(g['meta']['seed']), '--precision', g['meta']['precision'], '--out', str(out)]
    subprocess.run(cmd, cwd=str(REPO), env=env, check=True)
    return which, golden, g, out, json.loads(Path(str(out) + '.json').read_text())


def test_same_environment(runs):
    _, _, g, _, n = runs
    assert n['meta']['versions'] == g['meta']['versions']


def test_partition_identical(runs):
    _, _, g, _, n = runs
    assert n['partition'] == g['partition']


def test_rounds_identical(runs):
    which, _, g, _, n = runs
    assert sorted(n['rounds']) == sorted(g['rounds'])
    # Exact on both devices: everything that decides what happens next (allocation, FIM clusters, selection,
    # RNG states). Floats (FIM values, losses, accuracy) are exact on CPU and use the CP-1 GPU tolerance on GPU.
    exact = ['block_ids_list', 'rank_list', 'local_lr', 'fim_cluster_labels', 'selected', 'no_weight_lora',
             'rng_after_selection', 'rng_after_aggregation']
    floats = ['fim', 'losses', 'test_acc']
    if which == 'cpu':
        exact, floats = exact + floats, []
    for t in sorted(g['rounds'], key=int):
        a, b = g['rounds'][t], n['rounds'][t]
        for field in exact:
            assert a[field] == b[field], f'round {t}: {field} differs'
        for field in floats:
            assert _close(a[field], b[field]), f'round {t}: {field} differs beyond atol {GPU_ATOL}'


GPU_ATOL = 1e-6   # the CP-1 GPU regression tolerance (tests/test_regression.py)


def _close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and sorted(a) == sorted(b) and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= GPU_ATOL


def test_tensors_identical(runs):
    import torch
    which, golden, g, out, n = runs
    same = [t for t in g['rounds'] if n['rounds'][t]['global_sha'] == g['rounds'][t]['global_sha']]
    print(f'[equivalence/{which}] bit-identical aggregated tensors in {len(same)}/{len(g["rounds"])} rounds')
    if len(same) == len(g['rounds']):
        return
    gp = Path(str(golden) + '_tensors.pt')
    if which == 'cpu' or not gp.exists():
        msg = f'aggregated tensor hashes differ in rounds {sorted(set(g["rounds"]) - set(same))}'
        if gp.exists():
            gt, nt = torch.load(str(gp)), torch.load(str(out) + '_tensors.pt')
            msg += '; max abs diff ' + str(max(float((gt[t][k] - nt[t][k]).abs().max()) for t in gt for k in gt[t]))
        else:
            msg += f'; {gp} is missing (restore it from the golden backup, see tests/golden/README.md)'
        pytest.fail(msg)
    gt, nt = torch.load(str(gp)), torch.load(str(out) + '_tensors.pt')
    assert sorted(gt) == sorted(nt)
    for t in gt:
        assert sorted(gt[t]) == sorted(nt[t]), f'round {t}: key sets differ'
        for k in gt[t]:
            d = float((gt[t][k] - nt[t][k]).abs().max())
            assert d <= GPU_ATOL, f'round {t} {k}: max abs diff {d:.3e}'
