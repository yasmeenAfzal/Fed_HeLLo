"""Validation V4-V8 (docs/VALIDATION.md), CPU parts, each with a negative control.

test_v4_replay_tiny / _negative        log replay of a tiny S2 run; a corrupted logged K is caught
test_v5_invariants_tiny / _negative    invariants on dumped rounds of the tiny run; a wrong logged bytes_up is caught
test_v6_fairness_tiny / _negative      two tiny arms (S2, fedhello) of one group: same split hash, schedule and shared
                                       flags; a changed local_lr is caught
test_v6_selection_reads_val_only       select(), accept_s2j() and the FedPRISM-D check decide the same with the test
                                       accuracies replaced by garbage
test_v7_compare                        identical runs pass bit-exactly; one changed LoRA element fails
test_v8_original_path                  v8_original.py passes on this checkout (needs the base commit in git)
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'validation'))
sys.path.insert(0, str(REPO / 'scripts' / 'analysis'))
WRAP = os.environ.get('FEDPRISM_CAPTURE_WRAPPER')
needs_wrapper = pytest.mark.skipif(not WRAP, reason='needs the offline tiny wrapper')


def _tiny(out, cfg, dump=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    if dump:
        env.update(FEDPRISM_DUMP_DIR=str(dump), FEDPRISM_DUMP_ROUNDS='0,1,2,3')
    cmd = [sys.executable, WRAP, str(REPO / 'tests/golden/capture.py'), '--engine', 'fedprism', '--precision', 'no',
           '--config_name', f'experiments/golden/{cfg}.yaml', '--out', str(out)]
    subprocess.run(cmd, cwd=str(REPO), check=True, env=env, capture_output=True)
    return Path(str(out) + '_run') / 'log' / 'prism'


@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    if not WRAP:
        pytest.skip('needs the offline tiny wrapper')
    d = tmp_path_factory.mktemp('v4v8')
    s2 = _tiny(d / 's2', 'tiny_arm_fedprism_s2', dump=d / 'dump')
    fh = _tiny(d / 'fh', 'tiny_arm_fedhello')
    return {'s2': s2, 'fh': fh, 'dump': d / 'dump', 'root': d}


def _run(script, *args):
    p = subprocess.run([sys.executable, str(REPO / 'scripts/validation' / script), *map(str, args)],
                       capture_output=True, text=True, cwd=str(REPO))
    return p.returncode, p.stdout + p.stderr


@needs_wrapper
def test_v4_replay_tiny(tiny):
    rc, out = _run('v4_replay.py', '--run-dir', tiny['s2'])
    assert rc == 0, out
    import re
    counts = {k: (int(a), int(b)) for k, a, b in re.findall(r'(\w+) (\d+)/(\d+)', out)}
    assert all(counts[k][0] == counts[k][1] > 0 for k in ('K', 'P', 'Q', 'gate', 'lambda')), out


@needs_wrapper
def test_v4_replay_negative(tiny):
    bad = tiny['root'] / 'v4bad'
    shutil.copytree(tiny['s2'], bad)
    rows = [json.loads(x) for x in (bad / 'layers.jsonl').read_text().splitlines()]
    hit = next(r for r in rows if r.get('K') is not None and r.get('P_pred') is not None)
    hit['K'] = hit['K'] * 0.5 + 0.1
    (bad / 'layers.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    rc, out = _run('v4_replay.py', '--run-dir', bad)
    assert rc == 1 and 'FAIL' in out, out


@needs_wrapper
def test_v5_invariants_tiny(tiny):
    rc, out = _run('v5_invariants.py', tiny['dump'], tiny['s2'])
    assert rc == 0, out
    assert out.count('bytes_up') >= 4


@needs_wrapper
def test_v5_invariants_negative(tiny):
    bad = tiny['root'] / 'v5bad'
    shutil.copytree(tiny['s2'], bad)
    rows = [json.loads(x) for x in (bad / 'rounds.jsonl').read_text().splitlines()]
    rows[1]['bytes_up'] += 4
    (bad / 'rounds.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    rc, out = _run('v5_invariants.py', tiny['dump'], bad)
    assert rc == 1 and 'bytes_up logged' in out, out


def _as_runs(dirs):
    from cp10_runs import jl
    runs = {}
    for arm, d in dirs.items():
        man = json.loads((Path(d) / 'run_manifest.json').read_text())
        man['prism']['prism_eval_isolate_rng'] = True   # the tiny configs predate 0007c; as paired CP-10 runs
        runs[('tiny', arm, 0)] = {'man': man, 'path': Path(d), 'rounds': jl(Path(d) / 'rounds.jsonl'), 'job': '1'}
    return runs


@needs_wrapper
def test_v6_fairness_tiny(tiny):
    from v6_fairness import check
    runs = _as_runs({'fedprism_s2': tiny['s2'], 'fedhello': tiny['fh']})
    msgs = []
    assert check(runs, out=msgs.append), msgs
    assert all(r['man'].get('partition_sha256') for r in runs.values())


@needs_wrapper
def test_v6_fairness_negative(tiny):
    from v6_fairness import check
    runs = _as_runs({'fedprism_s2': tiny['s2'], 'fedhello': tiny['fh']})
    runs[('tiny', 'fedhello', 0)]['man']['config']['local_lr'] = 123.0
    msgs = []
    assert not check(runs, out=msgs.append)
    assert any('local_lr' in m for m in msgs)
    runs = _as_runs({'fedprism_s2': tiny['s2'], 'fedhello': tiny['fh']})
    runs[('tiny', 'fedhello', 0)]['man']['partition_sha256'] = '0' * 64
    assert not check(runs, out=lambda m: None)


@needs_wrapper
def test_v6_fairness_skips_not_paired(tiny):
    """V6a (patch 0024): a run made before the 0007c evaluation flags is listed as NOT PAIRED, not compared."""
    from v6_fairness import check
    runs = _as_runs({'fedprism_s2': tiny['s2'], 'fedhello': tiny['fh']})
    old = json.loads(json.dumps(runs[('tiny', 'fedhello', 0)]['man']))
    old['prism']['prism_eval_isolate_rng'] = None
    old['config']['local_lr'] = 123.0
    runs[('tiny', 'fedprism_kalman_v1', 0)] = dict(runs[('tiny', 'fedhello', 0)], man=old)
    msgs = []
    assert check(runs, out=msgs.append), msgs
    assert any('NOT PAIRED' in m and 'fedprism_kalman_v1' in m for m in msgs)


def _fake_ev(rng, n=100, collapse_at=None):
    ev = []
    for t in range(n):
        e = {'round': t, 'val_acc': float(rng.uniform(0.3, 0.5)), 'test_acc': float(rng.uniform(0.3, 0.5)),
             'val_stats': {'n_classes_pred': 1 if t == collapse_at else 50}}
        ev.append(e)
    return ev


def _poison(runs, rng):
    out = {}
    for k, r in runs.items():
        r2 = dict(r, ev=[dict(e, test_acc=float(rng.uniform(-5, 5))) for e in r['ev']])
        out[k] = r2
    return out


def test_v6_selection_reads_val_only(tmp_path):
    import select_cp10 as S
    import fedprism_d_check as D
    rng = np.random.default_rng(0)
    cands, refs, seeds, settings = S.S2J_PROTOCOL
    arms = cands + refs
    runs = {}
    for s in settings:
        for k in seeds:
            for a in arms:
                runs[(s, a, k)] = {'ev': _fake_ev(rng), 'n_rounds': 100, 'gpu': 'NVIDIA L40S'}
    poisoned = _poison(runs, np.random.default_rng(1))
    o1, o2 = [], []
    assert S.accept_s2j(runs, seeds, 100, out=o1.append) == S.accept_s2j(poisoned, seeds, 100, out=o2.append)
    assert o1 == o2
    o1, o2 = [], []
    c1 = S.select(runs, seeds, 100, out=o1.append, candidates=arms, settings=settings)
    c2 = S.select(poisoned, seeds, 100, out=o2.append, candidates=arms, settings=settings)
    assert c1 == c2 and c1 is not None and o1 == o2
    # FedPRISM-D check: metrics() reads drift.jsonl from the run dir; the verdict must not move with test_acc
    R = {}
    for s in ('sweep_E1', 'sweep_E5'):
        for k in (1, 2, 3):
            for a in ('fedprism_d_b05', 'fedhello'):
                d = tmp_path / f'{s}_{a}_{k}'
                d.mkdir()
                (d / 'drift.jsonl').write_text(json.dumps({'global_drift': {'one_minus_cos': float(rng.uniform(0, 1))}})
                                               + '\n')
                R[(s, a, k)] = {'ev': _fake_ev(rng), 'rounds': [], 'path': d, 'complete': True, 'model': 'L40S',
                                'man': {'prism': {'prism_eval_isolate_rng': True}}}
    P = _poison(R, np.random.default_rng(2))
    v1, r1 = D.check(R, 'fedprism_d_b05', 'fedhello', ['sweep_E1', 'sweep_E5'], [1, 2, 3], out=lambda m: None)
    v2, r2 = D.check(P, 'fedprism_d_b05', 'fedhello', ['sweep_E1', 'sweep_E5'], [1, 2, 3], out=lambda m: None)
    strip = lambda r: {s: {k: v for k, v in (x or {}).items() if k != 'test'} for s, x in r.items()}
    assert v1 == v2 and strip(r1) == strip(r2)
    assert any((x or {}).get('test') != (y or {}).get('test') for x, y in zip(r1.values(), r2.values()))


def test_v7_compare(tmp_path):
    from v7_determinism import compare
    a, b = tmp_path / 'a', tmp_path / 'b'
    for d in (a, b):
        d.mkdir()
        g = torch.Generator().manual_seed(0)
        rows = []
        for t in range(3):
            torch.save({'k1': torch.randn(4, 3, generator=g), 'k2': torch.randn(3, 4, generator=g)}, d / f'lora_r{t}.pt')
            rows.append({'round': t, 'train_loss': 1.0 / (t + 1), 'selected': [t, t + 1]})
        (d / 'rounds.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    assert compare(a, b, out=lambda m: None)
    x = torch.load(b / 'lora_r2.pt')
    x['k1'][0, 0] += 1e-3
    torch.save(x, b / 'lora_r2.pt')
    msgs = []
    assert not compare(a, b, out=msgs.append)
    assert compare(a, b, report=True, out=lambda m: None)   # cross-model mode reports, never fails


@pytest.mark.skipif(subprocess.run(['git', 'cat-file', '-e', 'c9cdb5e'], cwd=str(REPO)).returncode != 0,
                    reason='base commit c9cdb5e not in this clone')
def test_v8_original_path():
    rc, out = _run('v8_original.py')
    assert rc == 0, out
    assert 'V8: PASS' in out
