"""Baselines (CP-10d 0032): FedRA, straggler, exclusive (fedprism engine and the original depthfl engine), HETLoRA,
FlexLoRA, FLoRA (algorithms/engine/ffm_rankhet.py). The server arithmetic is checked against the authors' published
aggregators (TNI-playground/FedFM @ 8e503fa, Fed-pilot/algorithms/solver/global_aggregator.py; the relevant lines are
copied below as the reference); every engine is run through main.py on the tiny offline fixtures (no mocks)."""
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
import stage_c_fixtures as fx  # noqa: E402
from test_stage_c import run_main, jl, MAIN, KIND  # noqa: E402


# ------------------------------------------------------------------ reference: the authors' aggregators (verbatim core)
def ref_average_lora_hetfl(global_model, loc_updates):
    update_weights = []
    for updates in loc_updates:
        svd_weights = []
        keys = list(updates.keys())
        for i in range(0, len(keys), 2):
            tensorA = updates[keys[i]]
            tensorB = updates[keys[i + 1]]
            tensorSVD = torch.matmul(tensorB, tensorA)
            svd_weights.append(tensorSVD)
        frobenius_norm = np.linalg.norm(tensorSVD, 'fro')
        update_weights.append(frobenius_norm)
    update_weights = update_weights / np.sum(update_weights)
    for index, (u, w) in enumerate(zip(loc_updates, update_weights)):
        loc_updates[index] = {key: value * w for key, value in u.items()}
    d = {}
    for k in global_model:
        for lu in loc_updates:
            if k in lu:
                d.setdefault(k, []).append(lu[k])
    for k in global_model:
        if k in d:
            if 'lora_A' in k:
                for i in range(global_model[k].size(0)):
                    temp = [t[i, :] for t in d[k] if i < t.size(0)]
                    if temp:
                        global_model[k][i, :] = global_model[k][i, :] + torch.stack(temp).sum(dim=0)
            elif 'lora_B' in k:
                for i in range(global_model[k].size(1)):
                    temp = [t[:, i] for t in d[k] if i < t.size(1)]
                    if temp:
                        global_model[k][:, i] = global_model[k][:, i] + torch.stack(temp).sum(dim=0)
    return global_model


def ref_flexlora(loc_updates, R):
    """average_lora_flexlora_dropping for one module: mean of (R / r_i) B_i A_i, rank-R SVD (B = U S, A = V^T)."""
    tl = [torch.matmul(B, A) * (R / B.shape[1]) for A, B in loc_updates]
    avg = torch.mean(torch.stack(tl), dim=0)
    u, s, v = torch.svd(avg)
    return v.T[:R, :], u[:, :R] @ torch.diag(s[:R])


def ref_flora(loc_updates):
    A = torch.cat([a for a, _ in loc_updates], dim=0)
    B = torch.cat([b for _, b in loc_updates], dim=1)
    return torch.matmul(B, A)


def test_hetlora_matches_authors():
    from algorithms.engine.ffm_rankhet import hetlora_weights
    g = torch.Generator().manual_seed(0)
    R, din, dout = 8, 6, 5
    keys = [(0, 'q'), (0, 'v'), (1, 'q'), (1, 'v')]
    name = {k: f'layers.{k[0]}.{k[1]}.lora_' for k in keys}
    gA = {k: torch.randn(R, din, generator=g) for k in keys}
    gB = {k: torch.randn(dout, R, generator=g) for k in keys}
    ranks = [1, 4, 8]
    ups = [{k: (torch.randn(r, din, generator=g), torch.randn(dout, r, generator=g)) for k in keys} for r in ranks]
    # the authors' dict layout: A key then B key per module, in module order
    gm = {}
    for k in keys:
        gm[name[k] + 'A'] = gA[k].clone()
        gm[name[k] + 'B'] = gB[k].clone()
    loc = [{kk: v for k in keys for kk, v in ((name[k] + 'A', u[k][0]), (name[k] + 'B', u[k][1]))} for u in ups]
    ref = ref_average_lora_hetfl(gm, loc)
    w = hetlora_weights(ups, keys)
    for wi, r, u in zip(w, ranks, ups):
        for k in keys:
            gA[k][:r] += float(wi) * u[k][0]
            gB[k][:, :r] += float(wi) * u[k][1]
    for k in keys:
        assert torch.allclose(ref[name[k] + 'A'], gA[k], atol=1e-6) and torch.allclose(ref[name[k] + 'B'], gB[k], atol=1e-6)


def test_flexlora_and_flora_match_authors():
    from utils import fedhera_port as fh
    g = torch.Generator().manual_seed(1)
    R, alpha, din, dout = 8, 16.0, 7, 6
    ranks = [1, 4, 8]
    ups = [(torch.randn(r, din, generator=g), torch.randn(dout, r, generator=g)) for r in ranks]
    A, B = ref_flexlora(ups, R)
    ref_eff = (alpha / R) * (B @ A)                       # the global model's effective offset (peft scaling alpha / R)
    avg = sum((1.0 / len(ups)) * fh.product((a, b, alpha / a.shape[0])) for a, b in ups)
    uu, ss, vh = torch.linalg.svd(avg, full_matrices=False)
    mine = (uu[:, :R] * ss[:R]) @ vh[:R]
    assert torch.allclose(ref_eff, mine, atol=1e-5)
    assert torch.allclose(ref_flora(ups), sum(b @ a for a, b in ups), atol=1e-5)


# ------------------------------------------------------------------ engines through main.py
@pytest.fixture(scope='module')
def env(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp('baselines_fx'))


def _static_overrides(ds, arm):
    """The tiny LEDGAR / LLM fixtures have 4 layers: the 12- / 24-layer static sets of the real configs become the
    same pattern on 4 layers."""
    if KIND[ds] == 'image':
        return ''
    if arm == 'straggler':
        return ("heterogeneous_group0_lora = 2\nheterogeneous_group1_lora = 2\nheterogeneous_group2_lora = 2\n"
                "prism_static_layers = [[0, 2], [0, 2], [0, 2]]\n")
    if arm == 'exclusive':
        return ("heterogeneous_group0_lora = 0\nheterogeneous_group1_lora = 0\nheterogeneous_group2_lora = 4\n"
                "prism_static_layers = [[], [], [0, 1, 2, 3]]\n")
    if arm == 'straggler_original':
        return "heterogeneous_group0_lora = [0, 2]\nheterogeneous_group1_lora = [0, 2]\nheterogeneous_group2_lora = [0, 2]\n"
    if arm == 'exclusive_original':
        return "heterogeneous_group0_lora = []\nheterogeneous_group1_lora = []\nheterogeneous_group2_lora = [0, 1, 2, 3]\n"
    return ''


CASES = [('ledgar', 'fedra'), ('dolly15k', 'straggler'), ('natural_instruction', 'exclusive'),
         ('domainnet121', 'straggler'), ('ledgar', 'hetlora'), ('domainnet121', 'flexlora'),
         ('natural_instruction', 'flexlora_samples'), ('dolly15k', 'flora'), ('ledgar', 'flora_samples'),
         ('dolly15k', 'hetlora')]


@pytest.mark.parametrize('ds,arm', CASES)
def test_baseline_runs(env, tmp_path, ds, arm):
    p, rd = run_main(tmp_path, env, ds, arm, extra=_static_overrides(ds, arm))
    assert p.returncode == 0 and rd, (p.stdout[-2000:], p.stderr[-4000:])
    rounds, ev = jl(rd, 'rounds.jsonl'), jl(rd, 'eval.jsonl')
    n = 3 if KIND[ds] == 'causal_lm' else 2
    assert len(rounds) == len(ev) == n and all(0 <= e['test_acc'] <= 1 for e in ev)
    man = json.load(open(os.path.join(rd, 'run_manifest.json')))
    if arm in ('straggler', 'exclusive'):
        tiers = man['tier']
        for r in rounds:
            assert r['bytes_up'] >= 0
        if arm == 'exclusive':   # only top-tier clients upload
            lay = jl(rd, 'layers.jsonl')
            sel = rounds[0]['selected']
            n_top = sum(1 for i in sel if tiers[i] == 2)
            assert all(x['C'] == n_top for x in lay if x['round'] == 0)
        else:
            lay = [x for x in jl(rd, 'layers.jsonl') if x['round'] == 0]
            assert all((x['C'] > 0) == (x['layer'] in (man['prism']['prism_static_layers'][0])) for x in lay)
    if arm.startswith(('hetlora', 'flexlora', 'flora')):
        ranks = man['rankhet']['rankhet_ranks']
        tiers = man['tier']
        for r in rounds:
            assert r['client_ranks'] == [ranks[tiers[i]] for i in r['selected']]
            assert r['bytes_up'] > 0 and r['update_norm'] > 0
    if arm == 'fedra':   # a new random map each round: allocations differ between the rounds
        assert man['prism']['prism_alloc'] == 'uniform'


@pytest.mark.parametrize('ds,arm', [('ledgar', 'straggler_original'), ('domainnet121', 'exclusive_original')])
def test_original_depthfl_baselines(env, tmp_path, ds, arm):
    p, _ = run_main(tmp_path, env, ds, arm, extra=_static_overrides(ds, arm))
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])
    assert f'[STAGE_C] original engine algorithms.engine.ffm_fedavg_depthfl on {ds}' in p.stdout
    sys.path.insert(0, os.path.join(REPO, 'scripts', 'analysis'))
    from cp10_runs import load_runs
    R = load_runs([tmp_path], verbose=False)
    r = R[(f'{ds}/{MAIN[ds]}', arm, 0)]
    assert r['complete'] and len(r['ev']) == 2


def test_static_alloc_validation(env, tmp_path):
    p, _ = run_main(tmp_path, env, 'ledgar', 'straggler',
                    extra="prism_static_layers = [[0, 2], [0, 2], [0]]\nheterogeneous_group0_lora = 2\n"
                          "heterogeneous_group1_lora = 2\nheterogeneous_group2_lora = 2\n")
    assert p.returncode != 0 and 'prism_static_layers must list' in p.stderr
