"""CUDA start-up self-check (CP-10d 0040), called by main.py before any data or model is loaded.

Why: torch 2.0.1+cu118 (env fedhello) has no kernels built for the RTX PRO 6000 (sm_120). Its precompiled kernels
run there through the driver's PTX JIT, but "jiterator" ops are compiled at run time by NVRTC 11.8, which rejects
the architecture ("nvrtc: error: invalid value for --gpu-architecture (-arch)"). In the smoke (job 6873381) every
NI / Dolly arm on the RTX PRO 6000 trained its rounds and then failed in the round-3 evaluation, inside
transformers 4.31 generate()'s eos bookkeeping (`next_tokens.tile(..).ne(eos).prod(dim=0)`, an integer prod).
utils/eval_ext.greedy_generate no longer reaches that code; this check runs, on the run's GPU and before hours of
training, the operations a run needs and stops the run at once with a clear message if one fails:

  every task      : fp16 autocast matmul + softmax + backward, cumsum, argmax, cat, masked_fill, max / min reductions
  causal_lm tasks : a 2-layer model of the run's own architecture (its config from the HF cache, shrunk), generating
                    4 tokens through utils.eval_ext.greedy_generate (the evaluation code path), in fp16 autocast
It also probes the jiterator (the failing expression itself) and prints whether NVRTC works on this GPU; that probe
never fails the run, since no Stage C code path uses a jiterator op (tests/test_cp10d_0040.py audits the dispatched
ops on CPU). FEDPRISM_SKIP_CUDA_CHECK=1 skips the check. Without CUDA it does nothing.
"""
import os
import sys

import torch


class CudaCheckError(SystemExit):
    pass


def _sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def _autocast(device):
    """fp16 autocast on CUDA (as the runs: accelerate fp16); a no-op context on CPU (tests)."""
    import contextlib
    return (torch.autocast(device_type='cuda', dtype=torch.float16) if str(device).startswith('cuda')
            else contextlib.nullcontext())


def _arch():
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f'{p.name} (sm_{p.major}{p.minor})'


def jiterator_probe(device='cuda'):
    """(ok, error) for the integer prod reduction transformers 4.31 generate() uses."""
    try:
        nt = torch.tensor([5, 7], device=device)
        eos = torch.tensor([2], device=device)
        r = nt.tile(eos.shape[0], 1).ne(eos.unsqueeze(1)).prod(dim=0)
        _sync(device)
        return bool(r.sum().item() == 2), None
    except Exception as e:   # RuntimeError: nvrtc ...
        return False, f'{type(e).__name__}: {str(e).splitlines()[0][:200]}'


def basic_ops(device='cuda'):
    from utils.eval_ext import _all_emitted
    x = torch.randn(8, 16, device=device, requires_grad=True)
    w = torch.randn(16, 16, device=device)
    with _autocast(device):
        y = torch.softmax(x @ w, dim=-1)
    y.float().sum().backward()
    m = torch.ones(2, 5, dtype=torch.long, device=device)
    pos = m.cumsum(-1) - 1
    pos = pos.masked_fill(m == 0, 1)
    ids = torch.cat([pos, torch.argmax(y.detach(), dim=-1)[:2, None]], dim=-1)
    _all_emitted(ids, [1, 3])
    _sync(device)


def tiny_generation(model_name, device='cuda'):
    """4 greedy tokens from a 2-layer model of model_name's architecture (random weights) via greedy_generate."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from utils.eval_ext import greedy_generate
    cfg = AutoConfig.from_pretrained(model_name)
    for k, v in (('num_hidden_layers', 2), ('hidden_size', 64), ('intermediate_size', 128), ('ffn_dim', 128),
                 ('num_attention_heads', 2), ('num_key_value_heads', 2), ('word_embed_proj_dim', 64),
                 ('vocab_size', 128)):
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.pad_token_id, cfg.eos_token_id = 0, 2
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg).to(device).eval()
    model.generation_config.pad_token_id, model.generation_config.eos_token_id = 0, 2
    enc = {'input_ids': torch.tensor([[0, 5, 6, 7], [8, 9, 10, 11]], device=device),
           'attention_mask': torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], device=device)}
    with torch.no_grad(), _autocast(device):
        rows = greedy_generate(model, enc, 0, max_new_tokens=4)
    _sync(device)
    del model
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return rows


def startup_check(args, out=sys.stdout):
    if os.environ.get('FEDPRISM_SKIP_CUDA_CHECK') == '1' or not torch.cuda.is_available():
        return None
    from utils.datasets_ext import task_kind
    dev = _arch()
    step = 'basic ops'
    try:
        basic_ops()
        if getattr(args, 'dataset', None) and task_kind(args) == 'causal_lm':
            step = f'greedy generation ({args.model} architecture)'
            tiny_generation(args.model)
    except Exception as e:
        raise CudaCheckError(f'!! CUDA self-check failed on {dev} at {step}: {type(e).__name__}: '
                             f'{str(e).splitlines()[0][:300]}\n!! stopping before training (utils/cuda_check.py). '
                             f'Run this group on the other device model or fix the environment.')
    ok, err = jiterator_probe()
    print(f'[CUDA_CHECK] {dev}: basic ops ok' + (', generation path ok' if step != 'basic ops' else '') +
          f'; jiterator (NVRTC) {"ok" if ok else "NOT available: " + err} (not used by Stage C code paths)',
          file=out, flush=True)
    return {'device': dev, 'jiterator_ok': ok}
