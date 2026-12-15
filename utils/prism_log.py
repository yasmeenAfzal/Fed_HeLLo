"""Minimal FedPRISM run logging for the fast track (CP-8): run_manifest.json, rounds.jsonl, layers.jsonl,
eval.jsonl, events.log. Append-only JSONL, one flushed and fsynced line per record, each with
schema_version, run_id and round. Uses no random numbers. Full PART 2 logging is deferred."""
import json
import math
import os
import platform
import socket
import subprocess
import time
import uuid

SCHEMA_VERSION = 'fast-1'


def _clean(x):
    """JSON-safe: numpy / torch scalars to Python, non-finite floats to null."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, 'item') and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (ValueError, RuntimeError):
            x = x.tolist()
            return _clean(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


class RunLogger:
    def __init__(self, run_dir, enabled=True):
        self.run_dir = run_dir
        self.enabled = enabled
        self.run_id = uuid.UUID(int=0).hex if not enabled else time.strftime('%Y%m%d-%H%M%S-') + str(os.getpid())
        if enabled:
            os.makedirs(run_dir, exist_ok=True)

    def append(self, name, rec):
        if not self.enabled:
            return
        rec = dict(schema_version=SCHEMA_VERSION, run_id=self.run_id, **rec)
        line = json.dumps(_clean(rec), sort_keys=True)
        with open(os.path.join(self.run_dir, name), 'a') as f:
            f.write(line + '\n')
            f.flush()
            os.fsync(f.fileno())

    def event(self, msg):
        if not self.enabled:
            return
        with open(os.path.join(self.run_dir, 'events.log'), 'a') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')

    def manifest(self, args_dict, extra):
        if not self.enabled:
            return
        def git(*a):
            try:
                return subprocess.run(['git'] + list(a), capture_output=True, text=True, timeout=20).stdout.strip()
            except Exception:
                return None
        import torch, transformers, peft, accelerate, numpy
        man = {
            'schema_version': SCHEMA_VERSION, 'run_id': self.run_id,
            'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain', '--untracked-files=no')),
            'hostname': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'gpu_capability': list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
            'gpu_total_mib': (torch.cuda.get_device_properties(0).total_memory // 2**20) if torch.cuda.is_available() else None,
            'pack_n': os.environ.get('FEDPRISM_PACK_N'), 'gpu_type_requested': os.environ.get('GPU_TYPE'),
            'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'cuda': torch.version.cuda,
                         'transformers': transformers.__version__, 'peft': peft.__version__,
                         'accelerate': accelerate.__version__, 'numpy': numpy.__version__},
            'start_time': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'config': args_dict,
        }
        man.update(extra)
        with open(os.path.join(self.run_dir, 'run_manifest.json'), 'w') as f:
            json.dump(_clean(man), f, indent=1, sort_keys=True, default=str)


def partition_sha256(dict_users) -> str:
    """SHA-256 of the client partition (sorted sample indices per client, in client order). Logging only: reads the
    partition, draws no random number (validation V6)."""
    import hashlib
    import json as _json
    rows = [sorted(int(x) for x in dict_users[i]) for i in range(len(dict_users))]
    return hashlib.sha256(_json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
