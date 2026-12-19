"""Stage C memory check (CP-10d 0031, docs/STAGE_C.md): peak GPU memory of the heaviest step of each Stage C dataset,
on REAL data and the REAL models (HF cache), with the engines' own code, to decide whether every (dataset, arm) fits on
an L40S (48 GB) and an RTX PRO 6000 (96 GB). Run under `accelerate launch --config_file accelerate_single_gpu.yaml`
(fp16, as every run) through scripts/sbatch/stage_c_memcheck.sbatch.

Per dataset (main setting config, config/experiments/stage_c/<dataset>/<main>/), with the global model resident on the
GPU as in the engines (plus FedHera's evaluation copy for the fedhera rows):
  train_fedprism      one top-tier client (all l layers trainable; in this code base every Fed-HeLLo-family tier
                      back-propagates to layer 0, so the top tier is the worst case), LocalUpdateExactFreeze.lora_tuning,
                      `--steps` batches of the dataset's batch size; text: the LONGEST training examples
  train_fedprism_r64  the same at LoRA rank 64 (alpha 64 ViT / BERT, 128 LLM)
  train_fedhera_m2    FedHera M2 top tier: PrefixTail on every q / v module at (r_main, r_tot) = (16, 64)
  train_fedplora      Fed-PLoRA top tier: R parallel rank-1 adapters on every q / v module, all trained, a dropout
                      mask each (needs peft >= 0.10.0; on older peft the row says skipped)
  fim                 (LLMs) the causal FIM pass on the longest proxy-sized examples (utils/fim_ext.py)
  generate            (LLMs) greedy generation of the stage_c_gen_batch LONGEST test prompts, exactly 128 new tokens
Output: JSON rows (peak allocated / reserved, bytes resident before) and a table with the verdict for the GPU the job
ran on: FITS when the peak reserved memory is below 95% of that GPU's total memory (measured, torch). Run the sbatch
once per device model (L40S and RTX PRO 6000).

    accelerate launch --config_file accelerate_single_gpu.yaml scripts/resources/profile_stage_c.py --out p.json
CPU plumbing check (tests, tiny offline models): --tiny --datasets ledgar
"""
import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'stage_c'))

DATASETS = ('ledgar', 'domainnet121', 'natural_instruction', 'dolly15k')


class _Log:
    def info(self, *a, **k):
        pass


def load_args(ds, tiny_overrides=None, arm='fedprism'):
    from make_configs import main_settings
    from mmengine.config import Config
    from accelerate import Accelerator
    c = Config.fromfile(str(REPO / 'config' / 'experiments' / 'stage_c' / ds / main_settings()[ds] / f'sc_{arm}.yaml'))
    for k, v in (tiny_overrides or {}).items():
        setattr(c, k, v)
    c.accelerator = Accelerator()
    c.device = c.accelerator.device
    c.logger = _Log()
    c.seed = 0
    for k, v in (('freeze_datasplit', 0), ('repeat', 1), ('gpu', 0), ('vis_label_diversity', 0)):   # main.py's CLI defaults
        if k not in c:
            setattr(c, k, v)
    return c


def _tiny(ds):
    sys.path.insert(0, str(REPO / 'tests'))
    import stage_c_fixtures as fx
    from utils.datasets_ext import task_kind
    import types
    kind = task_kind(types.SimpleNamespace(dataset=ds))
    out = {}
    for line in fx.TINY[kind].strip().splitlines():
        k, v = line.split(' = ', 1)
        out[k] = eval(v)
    return out


def _sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


def measure(fn, dev):
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated() if dev.type == 'cuda' else None
    t0 = time.time()
    extra = fn() or {}
    _sync(dev)
    row = dict(seconds=round(time.time() - t0, 2), bytes_before=before,
               peak_allocated=torch.cuda.max_memory_allocated() if dev.type == 'cuda' else None,
               peak_reserved=torch.cuda.max_memory_reserved() if dev.type == 'cuda' else None, **extra)
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return row


def longest(dataset, n, key='input_ids'):
    lens = [len(x) for x in dataset[key]]
    order = sorted(range(len(lens)), key=lambda i: -lens[i])[:n]
    return order, [lens[i] for i in order]


def install_fedhera_all(model, r_main, r_tot, alpha, dropout):
    from utils import fedhera_port as fh
    from algorithms.engine.ffm_fedhera import lora_modules
    cm = lora_modules(model, True)
    gen = torch.Generator().manual_seed(0)
    pt = fh.PrefixTail()
    for k in sorted(cm):
        mod = cm[k]
        a, b = fh.default_lora_init(mod.out_features, mod.in_features, r_tot, gen)
        b.normal_(0, 0.01, generator=gen)
        pt.install(mod, k, a.to(mod.weight.device), b.to(mod.weight.device), r_main, r_tot, alpha, dropout)
    return pt, len(cm)


def profile_dataset(ds, steps, tiny):
    from torch.utils.data import DataLoader, Subset
    from utils import stage_c
    from utils.datasets_ext import DatasetSplitExt, collate_for, task_kind
    from algorithms.engine.ffm_prism import LocalUpdateExactFreeze
    args = load_args(ds, _tiny(ds) if tiny else None)
    dev = args.device
    kind = task_kind(args)
    parts = stage_c.load(args)
    args, dtrain, dtest, _, _, dict_users, dfim = parts
    l = int(args.lora_layer)
    n = steps * int(args.batch_size)
    if kind == 'image':
        idx, lens = list(range(n)), None
    else:
        idx, lens = longest(dtrain, n)
    rows = []

    def client_loader():
        return DataLoader(DatasetSplitExt(dtrain, idx, args), shuffle=False, collate_fn=collate_for(args, True),
                          batch_size=int(args.batch_size))

    def solver_args():
        a = copy.copy(args)
        a.block_ids_list = [list(range(l))]
        a.heterogeneous_group0_lora = l
        a.tau = 1
        return a

    import peft
    from packaging import version
    plora_ok = version.parse(peft.__version__) >= version.parse('0.10.0')
    if not plora_ok:
        rows.append(dict(dataset=ds, step='train_fedplora', skipped=f'peft {peft.__version__} < 0.10.0'))
    for name, rank in (('train_fedprism', None), ('train_fedprism_r64', 64), ('train_fedhera_m2', None)) + \
            ((('train_fedplora', None),) if plora_ok else ()):
        alpha = None if rank is None else (2 * rank if kind == 'causal_lm' else rank)
        _, net, _, _ = stage_c.model(args, {'prism_lora_r': rank, 'prism_lora_alpha': alpha})
        net.to(dev)
        keep = [net]                         # the global model stays on the GPU while a client trains
        model = copy.deepcopy(net)
        info = {}
        if name == 'train_fedhera_m2':
            keep.append(copy.deepcopy(net))  # FedHera's evaluation copy
            pc = net.peft_config['default']
            pt, nm = install_fedhera_all(model, 16, 64, float(pc.lora_alpha), float(pc.lora_dropout))
            info = {'fedhera_modules': nm, 'r_main': 16, 'r_tot': 64}
        if name == 'train_fedplora':         # Fed-PLoRA top tier: all P = R rank-1 components trainable, own dropout
            from algorithms.engine.ffm_rankhet import plora_install
            from algorithms.engine.ffm_fedhera import lora_modules
            from utils import fedhera_port as fh
            pc = net.peft_config['default']
            R, gen = int(pc.r), torch.Generator().manual_seed(0)
            cm = lora_modules(model, True)
            for k in sorted(cm):
                a_, b_ = fh.default_lora_init(cm[k].out_features, cm[k].in_features, R, gen)
                plora_install(cm[k], a_, b_, range(R), float(pc.lora_alpha) / R, float(pc.lora_dropout))
            info = {'fedplora_modules': len(cm), 'components': R}

        def run():
            LocalUpdateExactFreeze(args=solver_args()).lora_tuning(model=model, ldr_train=client_loader(),
                                                                   args=solver_args(), client_index=0,
                                                                   client_real_id=0, round=1, hete_group_id=0)
            return info
        r = measure(run, dev)
        rows.append(dict(dataset=ds, step=name, batch_size=int(args.batch_size), steps=steps,
                         max_tokens=max(lens) if lens else None, lora_r=rank or int(net.peft_config['default'].r),
                         **r))
        del model, keep, net
        gc.collect()
    if kind == 'causal_lm':
        from utils.fim_ext import FIMCalculatorExt
        _, net, _, _ = stage_c.model(args, {})
        net.to(dev)
        fidx, flens = longest(dfim, min(2, len(dfim)))
        floader = DataLoader(Subset(dfim, fidx), collate_fn=collate_for(args, False), batch_size=1)

        def run_fim():
            FIMCalculatorExt(args, copy.deepcopy(net), floader).compute_fim(empirical=True, verbose=False)
        rows.append(dict(dataset=ds, step='fim', batch_size=1, max_tokens=max(flens), **measure(run_fim, dev)))
        gb = int(getattr(args, 'stage_c_gen_batch', 32))
        pidx, plens = longest(dtest, gb)
        tok = args.tokenizer
        prompts = [dtest[i]['prompt'] for i in pidx]

        def run_gen():
            side = tok.truncation_side
            tok.truncation_side = 'left'
            enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=512)
            tok.truncation_side = side
            enc = {k: v.to(dev) for k, v in enc.items() if k in ('input_ids', 'attention_mask')}
            from accelerate import Accelerator
            acc = Accelerator()   # as utils/eval_ext._llm_eval: prepared model, generate on the unwrapped one
            m = acc.prepare(copy.deepcopy(net).eval())
            with torch.no_grad():
                acc.unwrap_model(m).generate(**enc, do_sample=False, num_beams=1, max_new_tokens=128, min_new_tokens=128,
                           pad_token_id=tok.pad_token_id)
            return {'prompt_tokens': int(enc['input_ids'].shape[1])}
        rows.append(dict(dataset=ds, step='generate', batch_size=gb, **measure(run_gen, dev)))
        del net
    return rows


def table(rows, total=None):
    g = None if total is None else total / 2 ** 30
    head = 'fits this GPU' + ('' if g is None else f' ({g:.1f} GiB, 95% rule)')
    out = [f'| dataset | step | batch | max tokens | peak alloc GiB | peak reserved GiB | {head} |',
           '|---|---|---|---|---|---|---|']
    for r in rows:
        pa, pr = r.get('peak_allocated'), r.get('peak_reserved')
        verdict = 'skipped: ' + r['skipped'] if r.get('skipped') else 'n/a (CPU)' if pr is None or g is None else ('FITS' if pr / 2 ** 30 < 0.95 * g else 'DOES NOT FIT')
        out.append(f"| {r['dataset']} | {r['step']} | {r.get('batch_size')} | {r.get('max_tokens') or ''} | "
                   f"{'' if pa is None else f'{pa / 2 ** 30:.2f}'} | {'' if pr is None else f'{pr / 2 ** 30:.2f}'} | "
                   f"{verdict} |")
    return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', nargs='*', default=list(DATASETS), choices=DATASETS)
    ap.add_argument('--steps', type=int, default=3)
    ap.add_argument('--tiny', action='store_true', help='CPU plumbing check with the test fixtures (no numbers)')
    a = ap.parse_args(argv)
    rows = []
    for ds in a.datasets:
        try:
            rows += profile_dataset(ds, a.steps, a.tiny)
        except torch.cuda.OutOfMemoryError as e:   # an OOM is a result: record it, continue with the next dataset
            rows.append(dict(dataset=ds, step='OOM', error=str(e)[:300]))
            gc.collect()
            torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None
        print(table([r for r in rows if r['dataset'] == ds and r['step'] != 'OOM'], total), flush=True)
    meta = {'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
            'versions': {m: __import__(m).__version__ for m in ('torch', 'transformers', 'peft', 'accelerate')}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump({'meta': meta, 'rows': rows}, f, indent=1)
    print(table([r for r in rows if r['step'] != 'OOM'], meta['gpu_total_bytes']))
    for r in rows:
        if r['step'] == 'OOM':
            print(f"!! {r['dataset']}: out of memory ({r['error'][:120]})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
