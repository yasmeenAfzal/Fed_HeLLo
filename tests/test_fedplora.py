"""Fed-PLoRA port (CP-10d 0033; algorithms/engine/ffm_rankhet.py, rankhet_mode fedplora; docs/BASELINES.md).

The reference is the authors' own code, TNI-playground/Fed-PLoRA @ 778c69b, copied unmodified into
tests/fixtures/fedplora_778c69b (sha256 checked below): their parallel one-rank LoRA Linear (plora_func/layer.py) and
their server aggregator (utils/global_aggregator.py). No mocks: the port runs on the installed peft (>= 0.10.0;
Aoraki's fedhello env has 0.10.0), transformers 4.31.0, torch 2.0.1."""
import hashlib
import importlib
import json
import os
import sys
import types

import pytest
import torch
import torch.nn as nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
FX = os.path.join(REPO, 'tests', 'fixtures', 'fedplora_778c69b')
SHA = {'plora_func/layer.py': '4e8cffe00c4d80e447bc0af4fde5a47a7c0758b5efe1c1a2e67b57d890d942f9',
       'plora_func/tensor_buffer.py': '0a1f3cfada671fe22423344e2c7e666fd245b83e126dab2677c27cda8a919c98',
       'utils/fedplora_global_aggregator.py': 'f8b5eec6a92c66180952e52051215572ff9908ab697af5cbf02691eca23fbe88'}

import peft  # noqa: E402
from packaging import version  # noqa: E402

if version.parse(peft.__version__) < version.parse('0.10.0'):
    pytest.skip(f'Fed-PLoRA port needs peft >= 0.10.0 (fedhello env); installed {peft.__version__}',
                allow_module_level=True)

from algorithms.engine.ffm_rankhet import plora_install, plora_read, average_lora_fedplora_dense  # noqa: E402


def _their_layer():
    sys.path.insert(0, FX)
    try:
        return importlib.import_module('plora_func.layer')
    finally:
        sys.path.remove(FX)


def _their_aggregator():
    spec = importlib.util.spec_from_file_location('fedplora_ga', os.path.join(FX, 'utils', 'fedplora_global_aggregator.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.average_lora_fedplora


def test_reference_files_unmodified():
    for rel, h in SHA.items():
        assert hashlib.sha256(open(os.path.join(FX, rel), 'rb').read()).hexdigest() == h, rel


def _pair(d_in=24, d_out=20, P=6, scale=2.0, p_drop=0.1, seed=0):
    """Their PLoRA Linear and the port (stock peft lora.Linear + plora_install) on the same base layer and factors."""
    from peft.tuners.lora.layer import Linear as PeftLinear
    torch.manual_seed(seed)
    base = nn.Linear(d_in, d_out)
    gA, gB = torch.randn(P, d_in) * 0.2, torch.randn(d_out, P) * 0.2
    L = _their_layer()
    theirs = L.Linear(nn.Linear(d_in, d_out), 'default', r=1, lora_alpha=scale, lora_dropout=p_drop, num_layer=P)
    theirs.base_layer.load_state_dict(base.state_dict())
    with torch.no_grad():
        for j in range(P):
            theirs.lora_A['default'][j].weight.copy_(gA[j:j + 1])
            theirs.lora_B['default'][j].weight.copy_(gB[:, j:j + 1])
    mine = PeftLinear(nn.Linear(d_in, d_out), 'default', r=P, lora_alpha=P, lora_dropout=p_drop)
    mine.base_layer.load_state_dict(base.state_dict())
    return theirs, mine, gA, gB


def test_forward_and_grad_match_theirs_with_dropout():
    P, scale = 6, 2.0
    theirs, mine, gA, gB = _pair(P=P, scale=scale)
    train_idx = [1, 4]
    plora_install(mine, gA, gB, train_idx, scale, 0.1)
    # their freezing: requires_grad False on the components outside the trained set
    for j in range(P):
        for m in (theirs.lora_A['default'][j], theirs.lora_B['default'][j]):
            m.weight.requires_grad_(j in train_idx)
    theirs.base_layer.weight.requires_grad_(False)
    theirs.base_layer.bias.requires_grad_(False)
    theirs.train(), mine.train()
    x = torch.randn(5, 7, 24)
    torch.manual_seed(123)
    yt = theirs(x)
    torch.manual_seed(123)
    ym = mine(x)
    # same RNG stream: one fresh dropout mask per component, in component order
    assert torch.allclose(yt, ym, atol=1e-6), (yt - ym).abs().max()
    torch.manual_seed(7)
    other = theirs(x)
    assert not torch.allclose(other, yt)          # dropout is active (masks differ between calls)
    (yt ** 2).sum().backward()
    (ym ** 2).sum().backward()
    for j in range(P):
        ta, tb = theirs.lora_A['default'][j].weight, theirs.lora_B['default'][j].weight
        ma, mb = mine.lora_A[f'plora{j}'].weight, mine.lora_B[f'plora{j}'].weight
        if j in train_idx:
            assert torch.allclose(ta.grad, ma.grad, atol=1e-5) and torch.allclose(tb.grad, mb.grad, atol=1e-5)
        else:
            assert ta.grad is None and ma.grad is None and mb.grad is None
    assert mine.lora_A['default'].weight.grad is None     # the module's own adapter is out of the forward
    a, b = plora_read(mine, P)
    assert torch.equal(a, gA) and torch.equal(b, gB)


def test_eval_forward_equals_dense_offset():
    P, scale = 6, 2.0
    theirs, mine, gA, gB = _pair(P=P, scale=scale)
    plora_install(mine, gA, gB, range(P), scale, 0.1)
    mine.eval()
    x = torch.randn(3, 24)
    ref = mine.base_layer(x) + x @ (scale * gB @ gA).T     # the engine evaluates with this dense offset
    assert torch.allclose(mine(x), ref, atol=1e-5)


def test_aggregator_matches_theirs():
    torch.manual_seed(0)
    P, d_in, d_out = 5, 8, 6
    keys = ['m0', 'm1']
    gA = {k: torch.randn(P, d_in) for k in keys}
    gB = {k: torch.randn(d_out, P) for k in keys}
    trained = [[0], [0, 2, 3], [1, 2, 3, 4], [3]]
    deltas = []
    for tr in trained:
        d = {}
        for k in keys:
            dA, dB = torch.zeros(P, d_in), torch.zeros(d_out, P)
            dA[tr] = torch.randn(len(tr), d_in)
            dB[:, tr] = torch.randn(d_out, len(tr))
            d[k] = (dA, dB)
        deltas.append(d)

    def name(k, w, j):
        return f'base_model.{k}.lora_{w}.default.{j}.weight'
    glob = {}
    for k in keys:
        for j in range(P):
            glob[name(k, 'A', j)] = gA[k][j:j + 1].clone()
            glob[name(k, 'B', j)] = gB[k][:, j:j + 1].clone()
    glob['classifier.weight'] = torch.zeros(2, 2)
    locs = [{**{name(k, 'A', j): d[k][0][j:j + 1].clone() for k in keys for j in range(P)},
             **{name(k, 'B', j): d[k][1][:, j:j + 1].clone() for k in keys for j in range(P)}} for d in deltas]
    ref, _ = _their_aggregator()(types.SimpleNamespace(agg_mode='ParallelFedAgg'), glob, locs)
    mA, mB = average_lora_fedplora_dense({k: v.clone() for k, v in gA.items()},
                                         {k: v.clone() for k, v in gB.items()}, deltas)
    for k in keys:
        for j in range(P):
            assert torch.allclose(ref[name(k, 'A', j)][0], mA[k][j], atol=1e-6)
            assert torch.allclose(ref[name(k, 'B', j)][:, 0], mB[k][:, j], atol=1e-6)
    # a component nobody trained keeps its value (the zero filter)
    gA2 = {k: v.clone() for k, v in gA.items()}
    average_lora_fedplora_dense(gA2, {k: v.clone() for k, v in gB.items()}, [deltas[0]])
    assert torch.equal(gA2['m0'][1], gA['m0'][1])


# ------------------------------------------------------------------ the engine through main.py
@pytest.fixture(scope='module')
def env(tmp_path_factory):
    import stage_c_fixtures as fx
    return fx.build(tmp_path_factory.mktemp('fedplora_fx'))


@pytest.mark.parametrize('ds', ['ledgar', 'dolly15k', 'domainnet121'])
def test_fedplora_engine_runs(env, tmp_path, ds):
    from test_stage_c import run_main, jl, KIND
    p, rd = run_main(tmp_path, env, ds, 'fedplora')
    assert p.returncode == 0 and rd, (p.stdout[-2000:], p.stderr[-4000:])
    rounds, ev = jl(rd, 'rounds.jsonl'), jl(rd, 'eval.jsonl')
    n = 3 if KIND[ds] == 'causal_lm' else 2
    assert len(rounds) == len(ev) == n and all(0 <= e['test_acc'] <= 1 for e in ev)
    man = json.load(open(os.path.join(rd, 'run_manifest.json')))
    assert man['rankhet']['rankhet_mode'] == 'fedplora'
    assert man['fedplora_upstream'] == 'TNI-playground/Fed-PLoRA@778c69b'
    ranks, tiers = man['rankhet']['rankhet_ranks'], man['tier']
    R = man['global_rank']
    for r in rounds:
        assert r['client_ranks'] == [ranks[tiers[i]] for i in r['selected']]
        assert r['update_norm'] > 0
        # upload: trained components only; download: all R components, to every client
        assert r['bytes_down'] * sum(r['client_ranks']) == r['bytes_up'] * R * len(r['selected'])
