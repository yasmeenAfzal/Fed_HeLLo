"""FedHera port on the REAL ViT-base LoRA model with the INSTALLED peft (CP-10d 0025). No mocks: the model is
transformers' ViT-base (google/vit-base-patch16-224-in21k from the local HF cache when it is there, else the same
architecture, ViTConfig defaults, with random weights), wrapped by the installed peft with the LoraConfig of
utils/model_utils.model_setup (r 16, alpha 16, query/value, dropout 0.1, classifier saved).

For M1 (matched tiers) and M2 (native tiers), as ffm_fedhera does it:
  round 0: PrefixTail.install of the default-init rank-r0 adapter on all 24 modules, one local step with the shared
           LocalUpdateExactFreeze, upload products, FedHera aggregation into Delta W;
  round 1: SVD of Delta W (svd_all), water-filling (allocate), SVD downlink (svd_push), prefix-gated install (trainable
           prefix r_main, frozen tail by forward hook), one local step, aggregation.
Checks: the install works on this peft (peft 0.10.0 requires use_rslora: the pre-0025 call raised TypeError there);
the module output equals base + scale (prefix + tail) exactly; the install leaves the global torch RNG unchanged;
the step changes the prefix and never the tail; the upload is the product delta; Delta W changes only where a
client trained.
"""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _vit_base():
    from transformers import AutoModelForImageClassification, ViTConfig, ViTForImageClassification
    labels = {f'c{i}': i for i in range(100)}
    try:
        m = AutoModelForImageClassification.from_pretrained(
            'google/vit-base-patch16-224-in21k', label2id=labels, id2label={i: k for k, i in labels.items()},
            ignore_mismatched_sizes=True, local_files_only=True)
        src = 'pretrained (local HF cache)'
    except Exception:   # no cache (sandbox): the same architecture, random weights
        torch.manual_seed(0)
        m = ViTForImageClassification(ViTConfig(num_labels=100, label2id=labels,
                                                id2label={i: k for k, i in labels.items()}))
        src = 'ViTConfig defaults, random weights'
    assert (m.config.hidden_size, m.config.num_hidden_layers, m.config.intermediate_size, m.config.patch_size) == \
        (768, 12, 3072, 16)
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=16, lora_alpha=16, target_modules=['query', 'value'], lora_dropout=0.1, bias='none',
                     modules_to_save=['classifier'])   # as utils/model_utils.model_setup (ViT)
    return get_peft_model(m, cfg), src


class _Args(dict):
    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


class _Log:
    def info(self, *a, **k):
        pass


@pytest.fixture(scope='module')
def net():
    import peft
    n, src = _vit_base()
    print(f'\npeft {peft.__version__}, model: {src}')
    return n


def _loader(seed):
    from torch.utils.data import DataLoader
    from algorithms.engine.ffm_fedavg_depthffm_fim import vit_collate_fn
    g = torch.Generator().manual_seed(seed)
    data = [(i, int(torch.randint(0, 100, (1,), generator=g)), torch.randn(3, 224, 224, generator=g)) for i in range(2)]
    return DataLoader(data, batch_size=2, shuffle=False, collate_fn=vit_collate_fn)


def _one_round(net, keys, specs, dense, tiers, budget, t, usv, alpha, dropout, l):
    """One FedHera round with two clients of different tiers, as ffm_fedhera (no drift, ATW lambda 1, agg 'fedhera')."""
    from utils import fedhera_port as fh
    from algorithms.engine.ffm_fedhera import lora_modules
    from algorithms.engine.ffm_prism import LocalUpdateExactFreeze
    args = _Args(lora_layer=l, block_ids_list=[list(range(l))] * 3, heterogeneous_group0_lora=6,
                 heterogeneous_group1_lora=9, heterogeneous_group2_lora=12, local_lr=0.01, tau=1, data_type='image',
                 logger=_Log())
    solver = LocalUpdateExactFreeze(args=args)
    deltas, report = [], []
    for ci, g in ((0, 0), (1, 2)):
        model = copy.deepcopy(net)
        cm = lora_modules(model)
        pt = fh.PrefixTail()
        init, r_tot, r_main = {}, {}, {}
        rng0 = torch.get_rng_state()
        if usv is None:
            r0 = max(1, min(8, int(tiers[g][1])))
            gen = torch.Generator().manual_seed(1000 + ci)
            for k in keys:
                a, b = fh.default_lora_init(specs[k][0], specs[k][1], r0, gen)
                pt.install(cm[k], k, a, b, r0, r0, alpha, dropout)
                init[k], r_tot[k], r_main[k] = (a.clone(), b.clone(), alpha / r0), r0, r0
        else:
            r_tot, r_main = fh.allocate(usv, specs, budget[g])
            for k in keys:
                rt, rm = int(r_tot[k]), int(r_main[k])
                if rt <= 0:
                    pt.install(cm[k], k, torch.zeros(0, specs[k][1]), torch.zeros(specs[k][0], 0), 0, 0, alpha, dropout)
                    continue
                a, b = fh.svd_push(usv[k], rt, alpha)
                init[k] = (a.clone(), b.clone(), alpha / rt)
                pt.install(cm[k], k, a, b, rm, rt, alpha, dropout)
        assert torch.equal(torch.get_rng_state(), rng0), 'install must not consume the global torch RNG'
        # forward of one module = base + scale (prefix + tail), exactly as the dense product (eval mode: no dropout)
        k0 = next(k for k in keys if int(r_tot[k]) > 0 and (usv is None or int(r_tot[k]) > int(r_main[k])))
        m0 = cm[k0]
        m0.eval()
        x = torch.randn(3, specs[k0][1])
        with torch.no_grad():
            want = x @ (m0.weight + fh.product(init[k0])).T + m0.get_base_layer().bias if hasattr(m0, 'get_base_layer') \
                else x @ (m0.weight + fh.product(init[k0])).T + m0.bias
            got = m0(x)
        assert torch.allclose(got, want, atol=1e-5), (k0, float((got - want).abs().max()))
        before = pt.full_factors()
        _, loss, _ = solver.lora_tuning(model=model, ldr_train=_loader(t * 10 + ci), args=args, client_index=ci,
                                        client_real_id=ci, round=t, hete_group_id=g)
        assert loss is not None and math.isfinite(float(loss))
        fac = pt.full_factors()
        pt.remove()
        moved = 0
        for k in keys:
            rt, rm = int(r_tot[k]), int(r_main[k])
            if rt <= 0:
                continue
            assert torch.equal(fac[k][0][rm:], before[k][0][rm:]) and torch.equal(fac[k][1][:, rm:], before[k][1][:, rm:]), \
                f'tail of {k} changed'
            moved += int(not torch.equal(fac[k][0][:rm], before[k][0][:rm]))
        assert moved > 0, 'the local step must change the trainable prefix'
        d = {}
        for k in keys:
            if k not in fac or fac[k][0].shape[0] == 0 or int(r_tot[k]) <= 0:
                continue
            d[k] = fh.product(fac[k]) - fh.product(init[k])
        deltas.append(d)
        report.append((g, int(sum(r_tot.values())), int(sum(r_main.values())), float(loss)))
    before = {k: v.clone() for k, v in dense.items()}
    for wi, d in zip((0.5, 0.5), deltas):
        for k, v in d.items():
            dense[k] = dense[k] + wi * v
    changed = sum(not torch.equal(dense[k], before[k]) for k in keys)
    trained = set().union(*[set(d) for d in deltas])
    assert changed > 0 and all(torch.equal(dense[k], before[k]) for k in keys if k not in trained)
    return report


@pytest.mark.parametrize('mode', ['matched', 'native'])   # M1, M2
def test_fedhera_real_vit_base_installed_peft(net, mode):
    import peft
    from utils import fedhera_port as fh
    from algorithms.engine.ffm_fedhera import lora_modules
    l = 12
    mods = lora_modules(net)
    keys = sorted(mods)
    assert len(keys) == 2 * l
    specs = {k: (mods[k].out_features, mods[k].in_features) for k in keys}
    assert all(v == (768, 768) for v in specs.values())
    pc = net.peft_config['default']
    alpha, dropout = float(pc.lora_alpha), float(pc.lora_dropout)
    tiers = fh.tier_targets(mode, {0: 6, 1: 9, 2: 12}, int(pc.r), l)
    budget = {g: fh.tier_budget(specs, tiers[g][0], tiers[g][1], 1.0 if mode == 'matched' else 1.1) for g in tiers}
    dense = {k: torch.zeros(specs[k]) for k in keys}
    r0 = _one_round(net, keys, specs, dense, tiers, budget, 0, None, alpha, dropout, l)
    usv = fh.svd_all(dense)
    r1 = _one_round(net, keys, specs, dense, tiers, budget, 1, usv, alpha, dropout, l)
    print(f'peft {peft.__version__} {mode}: round 0 {r0}; round 1 (tier, sum r_tot, sum r_main, loss) {r1}')
    assert any(rt > rm for _, rt, rm, _ in r1), 'round 1 must have a frozen tail somewhere'


def test_update_layer_compat_signature():
    """The helper passes exactly the parameters the installed update_layer takes (no TypeError)."""
    import inspect
    from peft.tuners.lora import LoraLayer
    from utils.fedhera_port import update_layer_compat, _UPDATE_LAYER_EXTRA
    names = list(inspect.signature(LoraLayer.update_layer).parameters)
    extra = [n for n in names[6:] if n in _UPDATE_LAYER_EXTRA]
    lin = torch.nn.Linear(8, 8)
    from peft import LoraConfig, get_peft_model
    m = get_peft_model(torch.nn.Sequential(lin), LoraConfig(r=2, target_modules=['0']))
    mod = next(x for x in m.modules() if hasattr(x, 'update_layer'))
    update_layer_compat(mod, 'default', 3, 16, 0.1)
    assert mod.lora_A['default'].weight.shape == (3, 8) and mod.r['default'] == 3
    assert set(extra) <= set(_UPDATE_LAYER_EXTRA)
