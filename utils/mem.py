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

CP-10d 0042, where the peak happens: TRACK (a PhaseMem) records per round the CUDA peak allocated / reserved memory of
each phase (train, eval and, inside the LLM evaluation, generate and teacher_forced) and the allocated memory after
every client. The engines (fedprism, fedhera, rankhet) log it as rounds.jsonl 'mem'; the run maxima per phase go into
the STAGE_C_PEAK_MEM line as 'phases' (smoke.py copies them to smoke.json 'peak_phases'). free_between_phases() runs
gc.collect() and torch.cuda.empty_cache() between training and evaluation (no computation changes). With the
environment variable FEDPRISM_MEM_TRACE=1 the tracker also records, on any device, the bytes of all live torch
tensors (distinct storages, found through the garbage collector) after every client and after the evaluation: the CPU
test that memory stays flat across clients and rounds (tests/test_cp10d_0042.py) reads it from rounds.jsonl.
"""
import atexit
import contextlib
import copy
import gc
import json
import os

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
    ov = TRACK.overall if 'TRACK' in globals() else {'peak_alloc_gb': 0.0, 'peak_reserved_gb': 0.0}
    rec = {'peak_alloc_gb': max(torch.cuda.max_memory_allocated(dev) / 2 ** 30, ov['peak_alloc_gb']),
           'peak_reserved_gb': max(torch.cuda.max_memory_reserved(dev) / 2 ** 30, ov['peak_reserved_gb']),
           'total_gb': torch.cuda.get_device_properties(dev).total_memory / 2 ** 30}
    if reset:
        torch.cuda.reset_peak_memory_stats(dev)
    return rec


def live_tensor_bytes():
    """Bytes of all live torch tensors (distinct storages; parameters and gradients included), any device."""
    seen, tot = set(), 0
    for o in gc.get_objects():
        try:
            if not torch.is_tensor(o):
                continue
            st = o.untyped_storage() if hasattr(o, 'untyped_storage') else o.storage().untyped()
            key = (st.device.type, st.data_ptr())
            if key in seen or st.data_ptr() == 0:
                continue
            seen.add(key)
            tot += st.nbytes()
        except Exception:
            continue
    return tot


def _cuda():
    return torch.cuda.is_available() and torch.cuda.is_initialized()


def free_between_phases():
    gc.collect()
    if _cuda():
        torch.cuda.empty_cache()


class PhaseMem(object):
    """Per-round phase peaks (see the module doc). begin/end bracket a top-level phase; sub(name) is a context
    manager for a phase inside it (its peak is folded into the enclosing phase too)."""

    def __init__(self):
        self.trace = os.environ.get('FEDPRISM_MEM_TRACE', '') == '1'
        self.run_max = {}
        self.row = None
        self.open = []
        self.overall = {'peak_alloc_gb': 0.0, 'peak_reserved_gb': 0.0}   # survives the per-phase resets

    def _fold(self):
        if not _cuda():
            return
        a = torch.cuda.max_memory_allocated() / 2 ** 30
        r = torch.cuda.max_memory_reserved() / 2 ** 30
        self.overall['peak_alloc_gb'] = max(self.overall['peak_alloc_gb'], a)
        self.overall['peak_reserved_gb'] = max(self.overall['peak_reserved_gb'], r)
        for name in self.open:
            ph = self.row['phases'].setdefault(name, {'peak_alloc_gb': 0.0, 'peak_reserved_gb': 0.0})
            ph['peak_alloc_gb'] = max(ph['peak_alloc_gb'], round(a, 3))
            ph['peak_reserved_gb'] = max(ph['peak_reserved_gb'], round(r, 3))

    def _reset(self):
        if _cuda():
            torch.cuda.reset_peak_memory_stats()

    def start_round(self):
        self.row = {'phases': {}, 'alloc_after_client_gb': [], 'live_after_client_bytes': [] if self.trace else None}
        self.open = []

    def begin(self, name):
        if self.row is None:
            self.start_round()
        self._fold()
        self._reset()
        self.open.append(name)
        self.row['phases'].setdefault(name, {'peak_alloc_gb': 0.0, 'peak_reserved_gb': 0.0})

    def end(self, name):
        self._fold()
        if name in self.open:
            self.open.remove(name)
        ph = self.row['phases'].get(name)
        if ph is not None:
            m = self.run_max.setdefault(name, {'peak_alloc_gb': 0.0, 'peak_reserved_gb': 0.0})
            for k in m:
                m[k] = max(m[k], ph[k])
        if self.trace and name == 'eval':
            self.row['live_after_eval_bytes'] = live_tensor_bytes()

    @contextlib.contextmanager
    def sub(self, name):
        if self.row is None:
            self.start_round()
        self.begin(name)
        try:
            yield
        finally:
            self.end(name)

    @contextlib.contextmanager
    def isolated(self, name):
        """CP-10d 0052: a block whose memory is recorded under its own name only (run_max[name]), NOT in the open
        phases nor in the run's overall peak (STAGE_C_PEAK_MEM peak_gb, which sizes the Stage D packing): the smoke's
        unchunked comparison pass of the LLM evaluation, which Stage D runs never execute. Caches are freed and the
        peak counters reset on both sides, so neither the enclosing phase nor what follows sees its memory."""
        if self.row is None:
            self.start_round()
        self._fold()
        saved_open, saved_overall = list(self.open), dict(self.overall)
        free_between_phases()
        self._reset()
        self.open = [name]
        self.row['phases'].setdefault(name, {'peak_alloc_gb': 0.0, 'peak_reserved_gb': 0.0})
        try:
            yield
        finally:
            self._fold()
            ph = self.row['phases'].pop(name, None)
            if ph is not None:
                m = self.run_max.setdefault(name, {'peak_alloc_gb': 0.0, 'peak_reserved_gb': 0.0})
                for k in m:
                    m[k] = max(m[k], ph[k])
                self.row.setdefault('isolated', {})[name] = ph
            self.overall = saved_overall
            self.open = saved_open
            free_between_phases()
            self._reset()

    def client(self):
        if self.row is None:
            self.start_round()
        if _cuda():
            self.row['alloc_after_client_gb'].append(round(torch.cuda.memory_allocated() / 2 ** 30, 3))
        if self.trace:
            self.row['live_after_client_bytes'].append(live_tensor_bytes())

    def take(self):
        """The round's record for rounds.jsonl (None values dropped), and start a new one."""
        row = self.row or {'phases': {}}
        self.row = None
        self.open = []
        return {k: v for k, v in row.items() if v not in (None, [], {})} or None


TRACK = PhaseMem()


def _print_peak():
    try:
        if not _cuda():
            return
        rec = peak_record()
        rec['gpu'] = torch.cuda.get_device_name(torch.cuda.current_device())
        if TRACK.run_max:
            rec['phases'] = TRACK.run_max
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
