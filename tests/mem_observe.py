"""CP-10d 0042 test helper: run main.py (argv as main.py's) in this process with an OBSERVER on the original engine's
client training: after every LocalUpdate.lora_tuning call (algorithms/solver/local_solver.py, original code, not
changed) and every evaluation (test.test_ledgar / test_vit), it appends utils.mem.live_tensor_bytes() to the JSON
lines file $FEDPRISM_MEM_OBSERVE. The wrapped calls run unchanged with the same arguments; nothing is replaced. Used by
tests/test_cp10d_0042.py for the original-engine arms, which log no rounds.jsonl. FEDPRISM_MEM_OBSERVE_KEEP=1 keeps every
client's returned state dict alive (a deliberate leak: the negative control that the flatness test detects one)."""
import json
import os
import runpy
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from utils.mem import live_tensor_bytes  # noqa: E402

OUT = os.environ['FEDPRISM_MEM_OBSERVE']
KEEP = os.environ.get('FEDPRISM_MEM_OBSERVE_KEEP') == '1'
_kept = []


def _rec(kind):
    with open(OUT, 'a') as f:
        f.write(json.dumps({'kind': kind, 'bytes': live_tensor_bytes()}) + '\n')


def _wrap(owner, name, kind):
    fn = getattr(owner, name)

    def w(*a, **k):
        out = fn(*a, **k)
        if KEEP and kind == 'client':
            _kept.append(out)
        _rec(kind)
        return out
    setattr(owner, name, w)


import algorithms.solver.local_solver as ls  # noqa: E402
import test as T  # noqa: E402
import algorithms.engine.ffm_fedavg_depthffm_fim as E  # noqa: E402
_wrap(ls.LocalUpdate, 'lora_tuning', 'client')
for mod in (T, E):
    for n in ('test_ledgar', 'test_vit'):
        if hasattr(mod, n):
            _wrap(mod, n, 'eval')
sys.argv = [os.path.join(REPO, 'main.py')] + sys.argv[1:]
runpy.run_path(os.path.join(REPO, 'main.py'), run_name='__main__')
