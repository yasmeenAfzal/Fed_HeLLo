"""CP-6: tests of prism_average_lora (algorithms/solver/global_aggregator.py). CPU only."""
import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from algorithms.solver.global_aggregator import (average_lora_depthfl, prism_average_lora,  # noqa: E402
                                                 prism_build_layer_map, prism_layer_of, PrismServerState)

ARGS = SimpleNamespace(peft='lora')


def vit_keys(l=2, r=2, h=3):
    """Key names and shapes exactly as PEFT wraps ViTForImageClassification (CP-0 §5), tiny sizes."""
    shapes = {}
    for j in range(l):
        for m in ('query', 'value'):
            base = f'base_model.model.vit.encoder.layer.{j}.attention.attention.{m}'
            shapes[f'{base}.lora_A.default.weight'] = (r, h)
            shapes[f'{base}.lora_B.default.weight'] = (h, r)
            shapes[f'{base}.weight'] = (h, h)
    shapes['base_model.model.classifier.modules_to_save.default.weight'] = (5, h)
    shapes['base_model.model.classifier.original_module.weight'] = (5, h)
    return shapes


def make_global(shapes, rng):
    return {k: torch.from_numpy(rng.normal(size=s)).float() for k, s in shapes.items()}


def make_updates(shapes, layers_per_client, rng, scale=1.0):
    ups = []
    for layers in layers_per_client:
        u = {}
        for k, s in shapes.items():
            if 'lora' in k and prism_layer_of(k) in layers:
                u[k] = torch.from_numpy(rng.normal(size=s) * scale).float()
        ups.append(u)
    return ups


def meta(n, pi, tier, lr=0.01, steps=2):
    return {'n': n, 'pi': pi, 'tier': tier, 'lr': lr, 'steps': steps}


# ------------------------------------------------------------------ layer map (CP-6 item 1)

@pytest.mark.parametrize('key,layer', [
    ('base_model.model.vit.encoder.layer.10.attention.attention.query.lora_A.default.weight', 10),
    ('base_model.model.bert.encoder.layer.3.attention.self.value.lora_B.default.weight', 3),
    ('base_model.model.model.layers.31.self_attn.q_proj.lora_A.default.weight', 31),      # LLaMA / Qwen
    ('base_model.model.model.decoder.layers.7.self_attn.v_proj.lora_B.default.weight', 7),  # OPT
    ('base_model.model.classifier.modules_to_save.default.weight', None),
])
def test_layer_regex(key, layer):
    assert prism_layer_of(key) == layer


def test_layer_map_every_lora_key_once():
    shapes = vit_keys(l=12)
    layers, plain = prism_build_layer_map(shapes.keys())
    assert sorted(layers) == list(range(12))
    lora = [k for k in shapes if 'lora_' in k]
    flat = [k for ks in layers.values() for k in ks]
    assert sorted(flat) == sorted(lora) and len(flat) == len(set(flat))
    assert plain == ['base_model.model.classifier.modules_to_save.default.weight']
    assert all('.layer.1.' in k for k in layers[1]) and all('.layer.11.' in k for k in layers[11])
    with pytest.raises(ValueError):
        prism_build_layer_map(['base_model.model.lora_A.default.weight'])


# ------------------------------------------------------------------ eq3 = existing aggregator

def test_eq3_uniform_reproduces_average_lora_depthfl_bitwise():
    rng = np.random.default_rng(0)
    shapes = vit_keys(l=12, r=16, h=24)
    g0 = make_global(shapes, rng)
    alloc = [sorted(rng.choice(12, c, replace=False).tolist()) for c in (6, 6, 9, 12, 6, 9, 12, 6, 9, 12)]
    ups = make_updates(shapes, alloc, rng)
    ref_model = average_lora_depthfl(ARGS, copy.deepcopy(g0), copy.deepcopy(ups))
    st = PrismServerState(g0, mode='eq3', kalman=False)
    m = [meta(500, np.full(12, 0.5), 0) for _ in alloc]
    out, _ = prism_average_lora(ARGS, copy.deepcopy(g0), copy.deepcopy(ups), m, st, round_=0)
    for k in g0:
        assert torch.equal(out[k], ref_model[k]), k


def _zero_upload_case():
    rng = np.random.default_rng(1)
    shapes = vit_keys(l=2)
    g0 = make_global(shapes, rng)
    ups = make_updates(shapes, [[0, 1], [0, 1]], rng)
    for k in ups[1]:
        if '.layer.1.' in k:
            ups[1][k] = torch.zeros_like(ups[1][k])     # allocated but frozen (CP-0 4.7): zero delta uploaded
    return g0, ups


def test_zero_upload_counted_like_baseline_by_default():
    """Review M1: with fix flags off a frozen-but-uploaded layer is counted, exactly as average_lora_depthfl
    does, so FedPRISM gets no fix the baselines lack (§0.6)."""
    g0, ups = _zero_upload_case()
    ref_model = average_lora_depthfl(ARGS, copy.deepcopy(g0), copy.deepcopy(ups))
    st = PrismServerState(g0, mode='eq3', kalman=False)
    out, diag = prism_average_lora(ARGS, copy.deepcopy(g0), ups, [meta(1, [1, 1], 0)] * 2, st)
    assert diag[1]['contributors'] == [0, 1] and diag[1]['zero_delta_contributors'] == 1
    for k in g0:
        assert torch.equal(out[k], ref_model[k]), k


def test_zero_upload_excluded_under_nonzero_rule():
    g0, ups = _zero_upload_case()
    st = PrismServerState(g0, mode='eq3', kalman=False, contributor_rule='nonzero')
    out, diag = prism_average_lora(ARGS, copy.deepcopy(g0), ups, [meta(1, [1, 1], 0)] * 2, st)
    assert diag[1]['contributors'] == [0] and diag[1]['zero_delta_contributors'] == 1
    k = 'base_model.model.vit.encoder.layer.1.attention.attention.query.lora_A.default.weight'
    assert torch.equal(out[k], g0[k] + ups[0][k])


def test_partial_layer_upload_raises():
    rng = np.random.default_rng(2)
    shapes = vit_keys(l=2)
    g0 = make_global(shapes, rng)
    ups = make_updates(shapes, [[0]], rng)
    ups[0].pop(next(k for k in ups[0] if 'lora_B' in k))
    with pytest.raises(ValueError):
        prism_average_lora(ARGS, g0, ups, [meta(1, [1, 1], 0)], PrismServerState(g0))


# ------------------------------------------------------------------ hand-computed 3-client, 2-layer example

def _toy():
    """Layer vectors are 1-D (r = 1, h = 1): each layer has query/value x lora_A/lora_B = 4 scalars."""
    shapes = vit_keys(l=2, r=1, h=1)
    g0 = {k: torch.zeros(s) for k, s in shapes.items()}
    # client deltas per layer: same value v on all 4 scalars of the layer
    vals = {0: {0: 1.0, 1: 3.0}, 1: {0: 2.0}, 2: {0: 4.0, 1: 5.0}}
    ups = []
    for i in range(3):
        u = {}
        for k in shapes:
            j = prism_layer_of(k)
            if 'lora' in k and j in vals[i]:
                u[k] = torch.full(shapes[k], vals[i][j])
        ups.append(u)
    pis = [[1.0, 0.5], [1.0, 0.25], [1.0, 1.0]]
    m = [meta(n, p, t) for n, p, t in zip([1, 1, 1], pis, [0, 1, 2])]
    return g0, ups, m


@pytest.mark.parametrize('mode,expected_l1', [
    ('eq3', (3.0 + 5.0) / 2),                                   # w3 = 1/2, 1/2 over C_1 = {0, 2}
    ('hajek', (3.0 / 0.5 + 5.0 / 1.0) / (1 / 0.5 + 1 / 1.0)),   # (omega/pi) normalised: 2/3, 1/3
    ('ht', (1 / 3) * 3.0 / 0.5 + (1 / 3) * 5.0 / 1.0),          # omega_i = 1/3 over S_t, unnormalised
    ('adaptive', (3.0 + 5.0) / 2),                              # no statistics yet at round 0 -> Eq. 3
])
def test_hand_computed_modes(mode, expected_l1):
    g0, ups, m = _toy()
    st = PrismServerState(g0, mode=mode, kalman=False)
    out, diag = prism_average_lora(ARGS, copy.deepcopy(g0), ups, m, st)
    l0 = {'eq3': 7 / 3, 'hajek': 7 / 3, 'ht': 7 / 3, 'adaptive': 7 / 3}[mode]   # pi = 1 everywhere on layer 0
    for k in g0:
        j = prism_layer_of(k)
        if 'lora' in k:
            want = l0 if j == 0 else expected_l1
            assert torch.allclose(out[k], torch.full_like(out[k], want), atol=1e-6), (mode, k, out[k], want)
    assert diag[1]['contributors'] == [0, 2]


def test_adaptive_after_statistics_hand_value():
    """Second round of the toy: the layer-1 statistics from round 0 give lambda* by the §1.4 formula."""
    g0, ups, m = _toy()
    st = PrismServerState(g0, mode='adaptive', kalman=False, sigma_mode='pooled')
    prism_average_lora(ARGS, copy.deepcopy(g0), ups, m, st)           # round 0: stats from C_1 = {0, 2}
    d0, d2 = np.full(4, 3.0), np.full(4, 5.0)
    s2 = float(np.sum((d0 - 4.0) ** 2) + np.sum((d2 - 4.0) ** 2))       # /(2-1)
    w3, wh = np.array([0.5, 0.5]), np.array([2 / 3, 1 / 3])
    b = max(float(np.sum(((wh - w3) @ np.stack([d0, d2])) ** 2)) - s2 * np.sum((wh - w3) ** 2), 0.0)
    num, den = b + s2 * (np.sum(w3 * w3) - np.sum(w3 * wh)), b + s2 * np.sum((wh - w3) ** 2)
    lam = float(np.clip(num / den, 0, 1))
    _, diag = prism_average_lora(ARGS, copy.deepcopy(g0), ups, m, st)
    assert np.isclose(diag[1]['lam'], lam)


def test_classifier_plain_average():
    rng = np.random.default_rng(3)
    shapes = vit_keys(l=2)
    g0 = make_global(shapes, rng)
    ups = make_updates(shapes, [[0], [1]], rng)
    ck = 'base_model.model.classifier.modules_to_save.default.weight'
    ups[0][ck] = torch.ones(shapes[ck]); ups[1][ck] = 3 * torch.ones(shapes[ck])
    out, _ = prism_average_lora(ARGS, copy.deepcopy(g0), ups, [meta(1, [1, 1], 0)] * 2, PrismServerState(g0))
    assert torch.allclose(out[ck], g0[ck] + 2.0)
    assert torch.equal(out['base_model.model.classifier.original_module.weight'],
                       g0['base_model.model.classifier.original_module.weight'])


# ------------------------------------------------------------------ invariants and speed

def test_shape_dtype_device_invariants():
    rng = np.random.default_rng(4)
    shapes = vit_keys(l=3, r=4, h=6)
    g0 = make_global(shapes, rng)
    st = PrismServerState(g0, mode='adaptive', kalman=True)
    for t in range(4):
        ups = make_updates(shapes, [[0, 1], [1, 2], [0, 2], [0, 1, 2]], rng)
        m = [meta(10, [2 / 3] * 3, 0), meta(10, [2 / 3] * 3, 0), meta(10, [2 / 3] * 3, 1), meta(10, [1] * 3, 2)]
        out, _ = prism_average_lora(ARGS, g0, ups, m, st, round_=t)
        for k in shapes:
            assert out[k].shape == torch.Size(shapes[k]) and out[k].dtype == torch.float32
            assert out[k].device.type == 'cpu' and torch.isfinite(out[k]).all()
        g0 = out


def test_runtime_64_clients_32_layers():
    """Vectorised: 64 clients x 32 layers (r 16, h 64) must aggregate in under 5 s on one CPU core."""
    rng = np.random.default_rng(5)
    shapes = vit_keys(l=32, r=16, h=64)
    g0 = make_global(shapes, rng)
    alloc = [sorted(rng.choice(32, 16, replace=False).tolist()) for _ in range(64)]
    ups = make_updates(shapes, alloc, rng)
    m = [meta(100, [0.5] * 32, i % 3) for i in range(64)]
    st = PrismServerState(g0, mode='adaptive', kalman=True)
    torch.set_num_threads(1)
    t0 = time.time()
    for t in range(2):
        g0, _ = prism_average_lora(ARGS, g0, ups, m, st, round_=t)
    assert (time.time() - t0) / 2 < 5.0


def test_rank_list_not_supported_yet():
    rng = np.random.default_rng(6)
    shapes = vit_keys(l=2)
    g0 = make_global(shapes, rng)
    with pytest.raises(NotImplementedError):
        prism_average_lora(SimpleNamespace(rank_list=[[16, 16]]), g0, [], [], PrismServerState(g0))
