"""CP-10d 0018: FedHera port (utils/fedhera_port.py, algorithms/engine/ffm_fedhera.py).

Unit tests (fast, everywhere):
  allocator           budgets respected, r_main <= r_tot, water-filling order (larger sigma first), r_tot = 0 gets
                      no r_main. (The port was also compared once with the upstream file on 300 random spectra,
                      outside this suite: identical r_tot and r_main; docs/FEDHERA_PORT.md.)
  svd_push            (alpha / rt) B A equals the rank-rt truncated SVD of Delta W.
  atw_lambda          their formula, clipping, and the never-uploaded default.
  tier_targets        M1 matched upload per setting (main 8/12/16, budget_3_6_12 4/8/16) and their native ratios.
  PrefixTail          forward = base + scale (B_prefix A_prefix + B_tail A_tail) x; only the prefix is trainable;
                      full_factors are copies; install does not consume the global torch RNG.
  default_lora_init   peft's default bound, private generator.
Engine test (needs FEDPRISM_CAPTURE_WRAPPER or FEDPRISM_SMOKE_MAINPY=1): 3 rounds of M1, M2 and FedHera+PRISM-agg
(with drift) through main.py on the tiny setup.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from mmengine.config import Config

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from utils import fedhera_port as fh  # noqa: E402


def _random_layers(rng, n):
    layers, bpc, cmem, ctime = {}, {}, {}, {}
    for j in range(n):
        k = f'm{j}'
        r = int(rng.integers(1, 32))
        layers[k] = {'sigma': np.sort(rng.gamma(0.5, 1.0, r))[::-1] * float(rng.uniform(0.1, 10))}
        d = int(rng.integers(16, 1024))
        bpc[k], cmem[k], ctime[k] = d * 2, d * 7, d * 1.7e-4
    return layers, bpc, cmem, ctime


def test_allocator_respects_budgets_and_order():
    rng = np.random.default_rng(0)
    for _ in range(100):
        layers, bpc, cmem, ctime = _random_layers(rng, int(rng.integers(2, 20)))
        B = int(rng.integers(1, sum(bpc.values()) * 10))
        T = float(rng.uniform(0, sum(ctime.values()) * 5))
        r_tot, _ = fh.allocate_r_tot_for_client(layers, B, bpc)
        assert sum(r_tot[k] * bpc[k] for k in r_tot) <= B
        assert all(0 <= r_tot[k] <= len(layers[k]['sigma']) for k in layers)
        r_main, _, _ = fh.allocate_r_main_for_client(layers, r_tot, 64000 * 2 ** 20, T, cmem, ctime)
        assert all(0 <= r_main[k] <= r_tot[k] for k in layers)
        assert sum(r_main[k] * ctime[k] for k in r_main) <= T + 1e-9


def test_allocator_prefers_energy_per_byte():
    layers = {'big': {'sigma': np.array([10.0, 9.0])}, 'small': {'sigma': np.array([0.1, 0.05])}}
    bpc = {'big': 100, 'small': 100}
    r_tot, _ = fh.allocate_r_tot_for_client(layers, 200, bpc)
    assert r_tot == {'big': 2, 'small': 0}


def test_svd_push_reconstructs_truncated_svd():
    g = torch.Generator().manual_seed(0)
    W = torch.randn(24, 16, generator=g)
    usv = fh.svd_all({'k': W})['k']
    for rt in (1, 4, 16):
        A, B = fh.svd_push(usv, rt, 16.0)
        assert A.shape == (rt, 16) and B.shape == (24, rt)
        ref = usv['U'][:, :rt] @ torch.diag(usv['S'][:rt]) @ usv['Vh'][:rt]
        assert torch.allclose((16.0 / rt) * B @ A, ref, atol=1e-5)
    A, B = fh.svd_push(usv, 16, 16.0)
    assert torch.allclose(B @ A, W, atol=1e-4)


def test_atw_lambda_formula():
    assert fh.atw_lambda(None, 0, 2.0) == pytest.approx(1 - math.exp(-0.5))
    assert fh.atw_lambda((0.5, 3), 3, 2.0) == pytest.approx(1 - math.exp(-1.5 * 4 / 2))
    assert fh.atw_lambda((0.5, 1), 3, 2.0) == pytest.approx(1 - math.exp(-(1 + 0.5 * 0.9 ** 2) * 4 / 2))
    assert fh.atw_lambda((-5.0, 3), 3, 2.0) == 0.0


def test_tier_targets_matched_and_native():
    main = fh.tier_targets('matched', {0: 6, 1: 9, 2: 12}, 16, 12)
    assert [main[g][1] for g in range(3)] == [8, 12, 16] and [main[g][0] for g in range(3)] == [1, 2, 4]
    bud = fh.tier_targets('matched', {0: 3, 1: 6, 2: 12}, 16, 12)
    assert [bud[g][1] for g in range(3)] == [4, 8, 16]
    assert fh.tier_targets('native', {0: 6, 1: 9, 2: 12}, 16, 12) == {0: (4, 32), 1: (8, 48), 2: (16, 64)}
    with pytest.raises(ValueError):
        fh.tier_targets('other', {0: 6}, 16, 12)
    specs = {('l', i): (768, 768) for i in range(24)}
    b = fh.tier_budget(specs, 1, 8, 1.0)
    assert b['B_down_bytes'] == 24 * 1536 * fh.BYTES_DOWN_MAIN * 8


def _lora_linear(d_in=12, d_out=10, seed=0):
    """A peft LoRA Linear built through get_peft_model, so it works on any peft (0.4.0 sandbox, 0.10.0 Aoraki)."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    net = get_peft_model(torch.nn.Sequential(torch.nn.Linear(d_in, d_out)),
                         LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=['0']))
    m = next(x for x in net.modules() if hasattr(x, 'update_layer'))
    m.weight.requires_grad_(False)
    return m


def test_prefix_tail_forward_and_factors():
    m = _lora_linear()
    g = torch.Generator().manual_seed(1)
    A, B = torch.randn(6, 12, generator=g), torch.randn(10, 6, generator=g)
    pt = fh.PrefixTail()
    rng = torch.get_rng_state()
    pt.install(m, 'k', A, B, 2, 6, 16.0, 0.1)
    assert torch.equal(torch.get_rng_state(), rng), 'install must not consume the global torch RNG'
    m.eval()
    x = torch.randn(3, 12, generator=g)
    want = x @ m.weight.T + m.bias + (16.0 / 6) * (x @ (B @ A).T)
    assert torch.allclose(m(x), want, atol=1e-5)
    assert m.lora_A['default'].weight.shape == (2, 12) and m.lora_A['default'].weight.requires_grad
    f = pt.full_factors()['k']
    assert torch.allclose(f[0], A) and torch.allclose(f[1], B) and f[2] == pytest.approx(16.0 / 6)
    with torch.no_grad():
        m.lora_A['default'].weight.add_(1.0)
    assert torch.allclose(f[0], A), 'full_factors must return copies, not views of the live weights'
    assert torch.allclose(fh.product(f), (16.0 / 6) * B @ A, atol=1e-5)
    pt.remove()
    assert torch.allclose(m(x), x @ m.weight.T + m.bias + (16.0 / 6) * (x @ (m.lora_B['default'].weight
                                                                    @ m.lora_A['default'].weight).T), atol=1e-5)


def test_prefix_tail_zero_rank_module():
    m = _lora_linear()
    pt = fh.PrefixTail()
    pt.install(m, 'k', torch.zeros(0, 12), torch.zeros(10, 0), 0, 0, 16.0, 0.1)
    m.eval()
    x = torch.randn(2, 12)
    assert torch.allclose(m(x), x @ m.weight.T + m.bias)


def test_default_lora_init_private():
    rng = torch.get_rng_state()
    a, b = fh.default_lora_init(10, 64, 8, torch.Generator().manual_seed(3))
    assert torch.equal(torch.get_rng_state(), rng)
    assert a.shape == (8, 64) and float(a.abs().max()) <= 1 / 8 and torch.count_nonzero(b) == 0
    a2, _ = fh.default_lora_init(10, 64, 8, torch.Generator().manual_seed(3))
    assert torch.equal(a, a2)


# ----------------------------------------------------------------------------------------- configs
SETTINGS = ['main', 'budget_3_6_12', 'fedhera_smoke', 'sweep_E1', 'sweep_E3', 'sweep_E5', 'sweep_E7']
FH_ARMS = ['fedhera_m1', 'fedhera_m2', 'fedhera_prismagg_m1', 'fedhera_prismagg_s2b_m1']


def cfg(setting, arm):
    return Config.fromfile(str(REPO / f'config/experiments/fedprism_cp10/{setting}/cp10_{arm}.yaml')).to_dict()


def test_cp10_fedhera_configs_share_fix_flags():
    fix = [k for k in cfg('main', 'fedhello') if k.startswith('fix_')] + ['prism_schedule', 'aggregate_head',
                                                                          'prism_val_holdout', 'round', 'tau']
    for s in SETTINGS:
        ref = cfg(s, 'fedhello')
        for a in FH_ARMS:
            c = cfg(s, a)
            assert c['method'] == 'fedhera'
            assert {k: c.get(k) for k in fix} == {k: ref.get(k) for k in fix}, (s, a)
            assert c['fedhera_tiers'] == ('native' if a.endswith('m2') else 'matched')
            assert c['fedhera_agg'] == ('prism' if 'prismagg' in a else 'fedhera')
        p, fp = cfg(s, 'fedhera_prismagg_m1'), cfg(s, 'fedprism')
        assert {k: p[k] for k in ('prism_agg', 'prism_kalman', 'prism_stage2')} == \
               {k: fp[k] for k in ('prism_agg', 'prism_kalman', 'prism_stage2')}
        p, fp = cfg(s, 'fedhera_prismagg_s2b_m1'), cfg(s, 'fedprism_s2b')
        assert {k: p[k] for k in ('prism_agg', 'prism_kalman', 'prism_stage2')} == \
               {k: fp[k] for k in ('prism_agg', 'prism_kalman', 'prism_stage2')}
    assert cfg('fedhera_smoke', 'fedhera_m1')['round'] == 3


TINY = "round = 3\nnum_users = 10\nnum_selected_users = 4\nbatch_size = 8\nprism_val_holdout = 500\ntau = 1\n"


@pytest.mark.skipif(not (os.environ.get('FEDPRISM_CAPTURE_WRAPPER') or os.environ.get('FEDPRISM_SMOKE_MAINPY')),
                    reason='needs the offline tiny wrapper or FEDPRISM_SMOKE_MAINPY=1')
@pytest.mark.parametrize('arm', ['fedhera_m1', 'fedhera_m2', 'fedhera_prismagg_m1'])
def test_fedhera_tiny_three_rounds(tmp_path, arm):
    conf = tmp_path / f'tiny_{arm}.py'
    conf.write_text(f"_base_ = ['{REPO}/config/experiments/golden/tiny_arm_{arm}.yaml']\n" + TINY)
    wrapper = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
    cmd = [sys.executable] + ([wrapper] if wrapper else []) + [str(REPO / 'main.py'), '--config_name', str(conf),
                                                               '--seed', '0']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(REPO) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    p = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    d = next(tmp_path.glob('**/prism*/rounds.jsonl')).parent
    rounds = [json.loads(x) for x in (d / 'rounds.jsonl').read_text().splitlines()]
    man = json.loads((d / 'run_manifest.json').read_text())
    assert len(rounds) == 3 and man['fedhera']['fedhera_tiers'] == ('native' if arm.endswith('m2') else 'matched')
    assert 'FedHera@13ea5c1' in man['fedhera_upstream']
    assert rounds[0]['bytes_down'] == 0 and rounds[1]['bytes_down'] > 0 and rounds[1]['bytes_up'] > 0
    assert rounds[2]['dense_norm'] > 0 and all(r['update_norm'] > 0 for r in rounds)
    if arm == 'fedhera_m1':   # tiny: 6 / 9 / 12 layers at r 16 over 12 layers -> r_tot 8 / 12 / 16 per module
        for g, rt in {'0': 8, '1': 12, '2': 16}.items():
            if g in rounds[1]['ranks_by_tier']:
                assert rounds[1]['ranks_by_tier'][g]['r_tot'] <= 24 * rt
    if arm == 'fedhera_prismagg_m1':
        assert rounds[1]['prism_contributors']
        drift = [json.loads(x) for x in (d / 'drift.jsonl').read_text().splitlines()]
        assert len(drift) == 3 and all(r['global_drift']['one_minus_cos'] is not None for r in drift)
        assert drift[0]['agg_err']['rel_err'] < 1e-5   # round 0: every client trains every module, PRISM = mean
        assert all(c['epochs'][-1]['norm_client'] > 0 for r in drift for c in r['clients'])
