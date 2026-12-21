"""GPU memory hygiene for the Stage C/D engines (CP-10d 0040).

release_amp_wrapper: accelerate 0.21 with native mixed precision (fp16 / bf16; the Stage C accelerate config uses fp16)
replaces model.forward by MethodType(autocast(forward), model) and stores model._original_forward, both in the
instance __dict__. A bound method of the model stored on the model is a reference cycle, so the model (a deep copy
of the global model per client and per evaluation: about 5.7 GB in fp32 for LLaMA-1B) is not freed when the last
name goes away, only when Python's cyclic garbage collector next runs. The smoke's LLM arms ran out of memory after
a few clients of round 0 with 43 GB allocated by one process (log/stage_c_smoke_6873370, class E). The same cycle is
copied by copy.deepcopy (a bound method is deep-copied bound to the copy), so a global model that was once prepared
by an evaluation passes the cycle on to every later copy. Removing the two instance attributes restores the class
forward and breaks the cycle: the model is then freed by reference counting, as without mixed precision. This
changes no computation (the attributes are only read inside accelerate's prepared forward).

release_accelerator: drops the references an Accelerator keeps to what it prepared (as Accelerator.free_memory, but
without its gc.collect / empty_cache and step reset).

on_copy(fn, net, *a, **k): fn(copy.deepcopy(net), *a, **k), then releases the copy, for evaluation functions that
create their own Accelerator (test.test_vit / test_ledgar: original code, unchanged).

peak_record(): torch.cuda peak allocated / reserved memory of this process in GB (None without CUDA).
report_peak_at_exit(): main.py registers it; at interpreter exit (also after an exception) it prints one line
  STAGE_C_PEAK_MEM {"peak_alloc_gb": .., "peak_reserved_gb": .., "total_gb": .., "gpu": ..}
which scripts/stage_c/smoke.py reads from each run's .out into smoke.json (peak_gb = peak reserved); the Stage D
packing is sized from it (scripts/stage_d/plan.py pack_from_peak).
"""
import atexit
import json
import copy

import torch

PEAK_TAG = 'STAGE_C_PEAK_MEM'


def _unwrap(model):
    while hasattr(model, 'module') and isinstance(model, (torch.nn.parallel.DistributedDataParallel,
                                                          torch.nn.DataParallel)):
        model = model.module
    return model


def release_amp_wrapper(model):
    """Remove accelerate's instance-level forward / _original_forward (see module doc). Returns True if removed."""
    if model is None:
        return False
    m = _unwrap(model)
    d = m.__dict__
    if '_original_forward' not in d:
        return False
    d.pop('_original_forward', None)
    d.pop('forward', None)
    return True


def release_accelerator(accelerator):
    for name in ('_models', '_optimizers', '_dataloaders', '_schedulers'):
        if isinstance(getattr(accelerator, name, None), list):
            setattr(accelerator, name, [])


def on_copy(fn, net, *a, **k):
    m = copy.deepcopy(net)
    try:
        return fn(m, *a, **k)
    finally:
        release_amp_wrapper(m)
        del m


def peak_record(reset=False):
    if not torch.cuda.is_available():
        return None
    dev = torch.cuda.current_device()
    rec = {'peak_alloc_gb': torch.cuda.max_memory_allocated(dev) / 2 ** 30,
           'peak_reserved_gb': torch.cuda.max_memory_reserved(dev) / 2 ** 30,
           'total_gb': torch.cuda.get_device_properties(dev).total_memory / 2 ** 30}
    if reset:
        torch.cuda.reset_peak_memory_stats(dev)
    return rec


def _print_peak():
    try:
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return
        rec = peak_record()
        rec['gpu'] = torch.cuda.get_device_name(torch.cuda.current_device())
        print(PEAK_TAG + ' ' + json.dumps(rec), flush=True)
    except Exception as e:   # never turn a finished run into a failure
        print(f'{PEAK_TAG} unavailable: {e!r}', flush=True)


def report_peak_at_exit():
    atexit.register(_print_peak)


def parse_peak(text):
    """The last STAGE_C_PEAK_MEM record in a run's stdout, or None."""
    rec = None
    for line in text.splitlines():
        if line.startswith(PEAK_TAG + ' {'):
            try:
                rec = json.loads(line[len(PEAK_TAG) + 1:])
            except json.JSONDecodeError:
                pass
    return rec
