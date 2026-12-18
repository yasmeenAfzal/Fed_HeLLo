"""Peak GPU memory of ONE client's local training, per arm family and tier (CP-10d 0026, docs/RESOURCES.md).
Not an accuracy run: random 224 x 224 images, random labels, a few steps of the arms' own local-training code.

Run under `accelerate launch --config_file accelerate_single_gpu.yaml` (fp16, as every CP-10 run) through
scripts/sbatch/resources_profile.sbatch. CPU dry run (plumbing only, tiny ViT, no memory numbers):
  python scripts/resources/profile_memory.py --tiny --batch-size 2 --steps 1 --out /tmp/profile_tiny.json

Configurations (k = layer budget 3 / 6 / 9 / 12; "top" = the top k layers, "with0" = layer 0 + the top k-1):
  impl_original_k{k}      the original LocalUpdate.lora_tuning (substring freeze, lr = 0 group), top-k set
  impl_fixed_k{k}_{top,with0}   LocalUpdateExactFreeze.lora_tuning (fedhello_fixed, fedavgm m05/m09 and fedprism all
                          train locally with this code; they differ only on the server), both layer sets
  true_k{k}_{top,with0}   HYPOTHETICAL true freezing: the same loop, but requires_grad = False outside the k layers and
                          AdamW over the trained parameters only (the reading of "memory to train k of 12 layers")
  impl_fixed_k{k}_top_r{r}  (--ranks, CP-10d 0028) the FedPRISM client at LoRA rank r (alpha = r)
  fedhera_m1_{main,budget}_t{g} / fedhera_m2_t{g}   the FedHera port: PrefixTail installed on all 24 modules with the
                          tier's (r_main, r_tot) all-module targets (utils/fedhera_port.tier_targets) spread as evenly
                          as integers allow, then LocalUpdateExactFreeze.lora_tuning with every layer trainable, as
                          ffm_fedhera does
Per configuration: torch.cuda.max_memory_allocated / max_memory_reserved over the training call, the memory held
before it (the client's model; anything else still resident is reported and subtracted from peak_allocated), parameters with requires_grad and parameters actually updated, the analytic grads +
AdamW state bytes (fp32, 4 + 8 bytes per parameter with requires_grad: AdamW keeps state for the lr = 0 group too),
and (torch >= 2.1) FLOPs per training sample from torch.utils.flop_counter.FlopCounterMode on one extra step.
The engines also keep the global model on the same GPU while a client trains (+ resident_bytes once); reported
separately, not added.
"""
import argparse
import copy
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

LAYER_RE = re.compile(r'\.layer\.(\d+)\.')


class _Args(dict):
    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


class _Log:
    def info(self, *a, **k):
        pass


def build_model(tiny, rank=16):
    """The CP-10 model: transformers ViT-base + peft LoRA exactly as utils/model_utils.model_setup (ViT branch);
    rank != 16: utils/lora_rank.model_setup_rank (alpha = rank, as the B1b arms).
    --tiny: the same wrapping on a 12-layer ViT with hidden size 32 (CPU dry run)."""
    from peft import LoraConfig, get_peft_model
    labels = {f'c{i}': i for i in range(100)}
    id2label = {i: k for k, i in labels.items()}
    if tiny:
        from transformers import ViTConfig, ViTForImageClassification
        torch.manual_seed(0)
        m = ViTForImageClassification(ViTConfig(hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                                                intermediate_size=64, image_size=32, patch_size=16, num_labels=100,
                                                label2id=labels, id2label=id2label))
        cfg = LoraConfig(r=rank, lora_alpha=rank, target_modules=['query', 'value'], lora_dropout=0.1, bias='none',
                         modules_to_save=['classifier'])
        return get_peft_model(m, cfg), 32, 'tiny ViT (hidden 32), random weights'
    a = _Args(model='google/vit-base-patch16-224-in21k', label2id=labels, id2label=id2label, device='cpu')
    if rank != 16:
        from utils.lora_rank import model_setup_rank
        _, net, _, _ = model_setup_rank(a, rank, rank)
        return net, 224, f'google/vit-base-patch16-224-in21k via utils.lora_rank.model_setup_rank (r {rank})'
    from utils.model_utils import model_setup
    _, net, _, _ = model_setup(a)
    return net, 224, 'google/vit-base-patch16-224-in21k via utils.model_utils.model_setup'


def loader(n_batches, batch_size, img, seed=0):
    from torch.utils.data import DataLoader
    from algorithms.engine.ffm_fedavg_depthffm_fim import vit_collate_fn
    g = torch.Generator().manual_seed(seed)
    data = [(i, int(torch.randint(0, 100, (1,), generator=g)), torch.randn(3, img, img, generator=g))
            for i in range(n_batches * batch_size)]
    return DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=vit_collate_fn)


def layer_set(k, kind, l=12):
    if kind == 'top':
        return list(range(l - k, l))
    if kind == 'with0':
        return sorted([0] + list(range(l - k + 1, l)))
    raise ValueError(kind)


def spread(total, n):
    """`total` (rounded) split over n integers as evenly as possible (larger first)."""
    total = int(round(total))
    base, extra = divmod(total, n)
    return [base + (1 if i < extra else 0) for i in range(n)]


def configs(ks, settings, ranks=()):
    from utils import fedhera_port as fh
    out = []
    for r in ranks:   # CP-10d 0028 (B1b): FedPRISM at rank r = LocalUpdateExactFreeze on the rank-r model
        for k in ks:
            out.append(dict(name=f'impl_fixed_k{k}_top_r{r}', kind='exact', k=k, set='top', rank=r))
    for k in ks:
        out.append(dict(name=f'impl_original_k{k}', kind='original', k=k, set='top'))
        for s in ('top', 'with0'):
            out.append(dict(name=f'impl_fixed_k{k}_{s}', kind='exact', k=k, set=s))
        for s in ('top', 'with0'):
            out.append(dict(name=f'true_k{k}_{s}', kind='true', k=k, set=s))
    for sname, layers in settings.items():
        t = fh.tier_targets('matched', dict(enumerate(layers)), 16, 12)
        for g, (rm, rt) in sorted(t.items()):
            out.append(dict(name=f'fedhera_m1_{sname}_t{g}', kind='fedhera', tier=g, r_main_eq=rm, r_tot_eq=rt))
    for g, (rm, rt) in sorted(fh.tier_targets('native', {}, 16, 12).items()):
        out.append(dict(name=f'fedhera_m2_t{g}', kind='fedhera', tier=g, r_main_eq=rm, r_tot_eq=rt))
    return out


def solver_args(l, trained, all_layers=False):
    return _Args(lora_layer=l, block_ids_list=[list(range(l)) if all_layers else list(trained)],
                 heterogeneous_group0_lora=len(trained), local_lr=0.01, tau=1, data_type='image', logger=_Log())


def true_freeze_tuning(model, ldr, args, trained):
    """HYPOTHETICAL true freezing: LocalUpdateExactFreeze's loop with requires_grad = False on the LoRA factors of
    the excluded layers and AdamW over the parameters that require grad (the head stays trainable)."""
    from accelerate import Accelerator, DistributedDataParallelKwargs
    trained = set(trained)
    for n, p in model.named_parameters():
        m = LAYER_RE.search(n)
        if 'lora_' in n and m is not None and int(m.group(1)) not in trained:
            p.requires_grad_(False)
    acc = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.local_lr)
    model, opt, dl = acc.prepare(model, opt, ldr)
    for _ in range(args.tau):
        for batch in dl:
            opt.zero_grad()
            acc.backward(model(**batch).loss)
            opt.step()


def install_fedhera(model, c):
    from utils import fedhera_port as fh
    from algorithms.engine.ffm_fedhera import lora_modules
    cm = lora_modules(model)
    keys = sorted(cm)
    n = len(keys)
    rts = spread(c['r_tot_eq'] * n, n)
    rms = spread(c['r_main_eq'] * n, n)
    gen = torch.Generator().manual_seed(0)
    pt = fh.PrefixTail()
    alpha, dropout = 16, 0.1
    for k, rt, rm in zip(keys, rts, rms):
        rm = min(rm, rt)
        mod = cm[k]
        d_out, d_in = mod.out_features, mod.in_features
        a, b = fh.default_lora_init(d_out, d_in, rt, gen)
        b.normal_(0, 0.01, generator=gen)
        pt.install(mod, k, a, b, rm, rt, alpha, dropout)
    return pt, {'r_tot_sum': int(sum(rts)), 'r_main_sum': int(sum(min(a, b) for a, b in zip(rms, rts))),
                'modules_trained': int(sum(1 for a, b in zip(rms, rts) if min(a, b) > 0)),
                'r_tot_per_module': sorted(set(rts)), 'r_main_per_module': sorted(set(rms))}


def counts(model, c, l=12):
    """After training: parameters with requires_grad, and parameters the arm's optimizer actually updates (a gradient
    and lr > 0)."""
    from algorithms.engine.ffm_prism import exact_frozen, substring_frozen
    req = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_req = sum(p.numel() for _, p in req)
    if c['kind'] in ('original', 'exact'):
        excluded = set(range(l)) - set(c['trained'])
        rule = (lambda n: substring_frozen(n, sorted(excluded))) if c['kind'] == 'original' \
            else (lambda n: exact_frozen(n, excluded))
        n_upd = sum(p.numel() for n, p in req if p.grad is not None and not rule(n))
    else:
        n_upd = sum(p.numel() for n, p in req if p.grad is not None)
    lora_req = sum(p.numel() for n, p in req if 'lora_' in n)
    return n_req, n_upd, lora_req


def run_one(base, c, dev, batch_size, steps, img, flop_counter):
    from algorithms.engine.ffm_prism import LocalUpdateExactFreeze
    from algorithms.solver.local_solver import LocalUpdate
    l = 12
    model = copy.deepcopy(base).to(dev)
    model.train()
    extra = {}
    pt = None
    if c['kind'] == 'fedhera':
        pt, extra = install_fedhera(model, c)
        trained = list(range(l))
    else:
        trained = layer_set(c['k'], c['set'], l)
    c = dict(c, trained=trained)
    if c['kind'] == 'true':   # flags set before counting
        for n, p in model.named_parameters():
            m = LAYER_RE.search(n)
            if 'lora_' in n and m is not None and int(m.group(1)) not in set(trained):
                p.requires_grad_(False)
    ldr = loader(steps, batch_size, img)
    args = solver_args(l, trained, all_layers=(c['kind'] == 'fedhera'))
    cuda = dev.type == 'cuda'
    gc.collect()
    model_bytes = sum(p.numel() * p.element_size() for p in model.parameters()) + \
        sum(b.numel() * b.element_size() for b in model.buffers())
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated() if cuda else None
    t0 = time.time()

    def train(dl):
        if c['kind'] == 'original':
            LocalUpdate(args=args).lora_tuning(model=model, ldr_train=dl, args=args, client_index=0, client_real_id=0,
                                               round=1, hete_group_id=0)
        elif c['kind'] in ('exact', 'fedhera'):
            LocalUpdateExactFreeze(args=args).lora_tuning(model=model, ldr_train=dl, args=args, client_index=0,
                                                          client_real_id=0, round=1, hete_group_id=0)
        else:
            true_freeze_tuning(model, dl, args, trained)

    train(ldr)
    if cuda:
        torch.cuda.synchronize()
    secs = time.time() - t0
    # parameters that actually received a gradient (peft 0.4 leaves the unused classifier.original_module with
    # requires_grad = True; it never gets a gradient, so AdamW keeps no state for it)
    n_grad = sum(p.numel() for p in model.parameters() if p.grad is not None)
    n_req, n_upd, lora_req = counts(model, c, l)
    peak = torch.cuda.max_memory_allocated() if cuda else None
    peak_res = torch.cuda.max_memory_reserved() if cuda else None
    fl = None
    if flop_counter:
        try:
            from torch.utils.flop_counter import FlopCounterMode
            fc = FlopCounterMode(display=False)
            with fc:
                train(loader(1, batch_size, img, seed=1))
            fl = fc.get_total_flops() / batch_size
        except ImportError:
            fl = 'unavailable (torch < 2.1)'
    if pt is not None:
        pt.remove()
    del model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    gradopt = 12 * n_grad
    row = dict(c, trained=trained, params_requires_grad=n_req, params_with_grad=n_grad, params_updated=n_upd,
               lora_params_requires_grad=lora_req,
               lowest_grad_layer=0 if c['kind'] in ('original', 'exact', 'fedhera') else min(trained),
               batch_size=batch_size, steps=steps, seconds=round(secs, 3),
               bytes_before=before, client_model_bytes=model_bytes,
               other_resident_bytes=None if before is None else before - model_bytes,
               peak_allocated_raw=peak, peak_reserved=peak_res,
               # the client's own peak: anything else still resident on the GPU (should be ~0) is subtracted
               peak_allocated=None if peak is None else peak - (before - model_bytes),
               grads_adamw_bytes_analytic=gradopt,
               activations_workspace_bytes=None if peak is None else peak - before - gradopt,
               flops_per_sample_counter=fl, **extra)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--steps', type=int, default=3)
    ap.add_argument('--tiny', action='store_true', help='CPU dry run on a tiny ViT (no memory numbers)')
    ap.add_argument('--only', default=None, help='regex on configuration names')
    ap.add_argument('--no-flop-counter', action='store_true')
    ap.add_argument('--ranks', type=int, nargs='*', default=[],
                    help='also profile the FedPRISM client at these LoRA ranks (B1b: 32 64)')
    a = ap.parse_args(argv)
    dev = torch.device('cuda' if torch.cuda.is_available() and not a.tiny else 'cpu')
    base, img, src = build_model(a.tiny)
    base.to('cpu')
    bases = {16: base}
    resident = sum(p.numel() * p.element_size() for p in base.parameters()) + \
        sum(b.numel() * b.element_size() for b in base.buffers())
    settings = {'main': [6, 9, 12], 'budget': [3, 6, 12]}
    rows = []
    cs = configs([3, 6, 9, 12], settings, a.ranks)
    if a.only:
        cs = [c for c in cs if re.search(a.only, c['name'])]
    import peft
    import transformers
    for c in cs:
        rk = c.get('rank', 16)
        if rk not in bases:
            bases[rk] = build_model(a.tiny, rk)[0].to('cpu')
        r = run_one(bases[rk], c, dev, a.batch_size, a.steps, img, not a.no_flop_counter)
        rows.append(r)
        pk = '-' if r['peak_allocated'] is None else f"{r['peak_allocated'] / 2**20:.0f} MiB"
        print(f"{r['name']:24s} peak {pk:>10s}  with_grad {r['params_with_grad']:>9,d}  "
              f"updated {r['params_updated']:>9,d}  {r['seconds']:.1f}s", flush=True)
    meta = dict(model=src, device=str(dev),
                gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else None,
                gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory if dev.type == 'cuda' else None,
                mixed_precision=os.environ.get('ACCELERATE_MIXED_PRECISION'),
                torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                batch_size=a.batch_size, steps=a.steps, resident_model_bytes=resident,
                slurm_job_id=os.environ.get('SLURM_JOB_ID'), hostname=os.uname().nodename,
                time=time.strftime('%Y-%m-%dT%H:%M:%S'))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({'meta': meta, 'configs': rows}, indent=1, default=str))
    print(f'wrote {a.out} ({len(rows)} configurations)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
