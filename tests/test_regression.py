"""CP-1 regression test: the Fed-HeLLo bone engine must reproduce its golden capture.

Re-runs tests/golden/capture.py (in a subprocess, same config, seed 0) and compares with the stored golden
for the current device:
  - CPU golden (fedhello_bone_cpu): everything exact, including every aggregated tensor hash and the losses
  - GPU golden (fedhello_bone_gpu, fp16 as in accelerate_single_gpu.yaml): allocations, sampled clients,
    FIM cluster labels and RNG-state hashes exact; aggregated tensors allclose(atol=1e-6, rtol=0);
    losses allclose(atol=1e-6, rtol=0)
The library versions must equal the golden's; otherwise the test fails and says so (a golden is only
meaningful in the environment it was captured in).

Run:  python -m pytest -q tests/test_regression.py            (device chosen automatically)
      FEDPRISM_GOLDEN=cpu python -m pytest -q tests/test_regression.py   (force the CPU golden)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO / 'tests' / 'golden'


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
        msg = f'no golden {golden}.json yet (capture it first, see tests/golden/capture.py)'
        if os.environ.get('FEDPRISM_GOLDEN'):
            pytest.fail(msg)   # a requested comparison must never pass by skipping
        pytest.skip(msg)
    g = json.loads(Path(str(golden) + '.json').read_text())
    out = tmp_path_factory.mktemp('regression') / f'rerun_{which}'
    env = dict(os.environ)
    if which == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
    # FEDPRISM_CAPTURE_WRAPPER: optional script that runs capture.py under a shim (offline testing only)
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [str(GOLDEN_DIR / 'capture.py'), '--config_name', g['meta']['config_name'],
           '--seed', str(g['meta']['seed']), '--precision', g['meta']['precision'], '--out', str(out)]
    subprocess.run(cmd, cwd=str(REPO), env=env, check=True)
    n = json.loads(Path(str(out) + '.json').read_text())
    return which, golden, g, out, n


def test_same_environment(runs):
    which, golden, g, out, n = runs
    assert n['meta']['versions'] == g['meta']['versions'], \
        f"library versions differ from the golden:\n golden {g['meta']['versions']}\n now    {n['meta']['versions']}"
    assert n['meta']['config_sha'] == g['meta']['config_sha'], 'golden config file changed'


def _gpu_model(name):
    n = str(name or '').upper().replace(' ', '')
    return 'L40S' if 'L40S' in n else 'L40' if 'L40' in n else 'RTX6000' if 'RTX' in n and '6000' in n else str(name)


def test_same_device_model(runs):
    # CP-10d 0009: aoraki_gpu_L40 holds L40 and L40S nodes; a GPU golden is only valid on its own device model
    _, _, g, _, n = runs
    if g['meta'].get('gpu_name') or n['meta'].get('gpu_name'):
        assert _gpu_model(n['meta'].get('gpu_name')) == _gpu_model(g['meta'].get('gpu_name')), \
            f"device model differs from the golden: golden {g['meta'].get('gpu_name')}, now {n['meta'].get('gpu_name')}"


def test_partition(runs):
    _, _, g, _, n = runs
    assert n['partition'] == g['partition']


def test_rounds_exact_fields(runs):
    _, _, g, _, n = runs
    assert sorted(n['rounds']) == sorted(g['rounds'])
    for t in sorted(g['rounds'], key=int):
        a, b = g['rounds'][t], n['rounds'][t]
        for field in ('block_ids_list', 'rank_list', 'local_lr', 'fim_cluster_labels', 'selected',
                      'no_weight_lora', 'rng_after_selection', 'rng_after_aggregation'):
            assert a[field] == b[field], f'round {t}: {field} differs'


def test_global_tensors_and_losses(runs):
    import torch
    which, golden, g, out, n = runs
    if which == 'cpu':
        for t in g['rounds']:
            assert n['rounds'][t]['global_sha'] == g['rounds'][t]['global_sha'], f'round {t}: tensor hash differs'
            assert n['rounds'][t]['losses'] == g['rounds'][t]['losses'], f'round {t}: losses differ'
            assert n['rounds'][t]['fim'] == g['rounds'][t]['fim'], f'round {t}: FIM differs'
        return
    gpath = Path(str(golden) + '_tensors.pt')
    assert gpath.exists(), (f'{gpath} is not in git; restore it from the golden backup and check it with '
                            f'sha256sum -c tests/golden/tensors.sha256 (see tests/golden/README.md)')
    gt = torch.load(str(gpath))
    nt = torch.load(str(out) + '_tensors.pt')
    assert sorted(gt) == sorted(nt)
    for t in gt:
        assert sorted(gt[t]) == sorted(nt[t]), f'round {t}: key sets differ'
        for k in gt[t]:
            assert torch.allclose(gt[t][k], nt[t][k], atol=1e-6, rtol=0), \
                f'round {t} {k}: max abs diff {(gt[t][k] - nt[t][k]).abs().max().item():.3e}'
    for t in g['rounds']:
        la, lb = torch.tensor(g['rounds'][t]['losses']), torch.tensor(n['rounds'][t]['losses'])
        assert torch.allclose(la, lb, atol=1e-6, rtol=0), f'round {t}: losses differ'
