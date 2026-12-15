"""V8 (docs/VALIDATION.md): the fedhello_original arm runs the original Fed-HeLLo code.

  python scripts/validation/v8_original.py [--base c9cdb5e] [--logs log/]

Checks, against the pre-FedPRISM commit (default c9cdb5e):
  a) every file on the original code path is byte-identical to the base (git diff empty): the engine
     ffm_fedavg_depthffm_fim.py, local_solver.py, test.py and utils/{data_pre_process, model_utils, log_utils,
     fim_calculator, noniid_patitioner}.py, the model/ folder;
  b) algorithms/solver/global_aggregator.py: the base file is a prefix of the current file (append-only; the only
     other byte is the newline after the old last line, which had none) and the four functions the original engine
     imports (average, average_lora, average_lora_depthfl, weighted_average_lora_depthfl) have identical source;
     importing the appended code draws no random number (numpy, torch and python RNG states unchanged);
  c) main.py: prints every hunk of the diff and checks that no base line was removed or changed (added lines only);
  d) the resolved config of the original arm in each confirmation setting, against the Fed-HeLLo paper config it
     inherits from: every key that differs is printed (expected: round, heterogeneous_group, and keys the original
     engine does not read);
  e) with --logs: for every fedhello_original run found (run_meta.json), the seed, rounds, GPU and job it used.
Exit code 0 iff a), b) and c) hold.
"""
import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UNCHANGED = ['algorithms/engine/ffm_fedavg_depthffm_fim.py', 'algorithms/solver/local_solver.py', 'test.py',
             'utils/data_pre_process.py', 'utils/model_utils.py', 'utils/log_utils.py', 'utils/fim_calculator.py',
             'utils/noniid_patitioner.py', 'model/']
AGG = 'algorithms/solver/global_aggregator.py'
AGG_FUNCS = ['average', 'average_lora', 'average_lora_depthfl', 'weighted_average_lora_depthfl']
PAPER = 'config/experiments/cifar100_vit_lora/depthffm_fim/' \
        'image_cifar100_vit_fedavg_depthffm_fim-6_9_12-bone_noniid-pat_10_dir-noprior-s50-e50.yaml'
CONFIRM = ['confirm_main', 'confirm_budget_3_6_12', 'confirm_k5', 'confirm_r500']


def git(*a):
    return subprocess.run(['git', *a], cwd=REPO, capture_output=True, text=True, check=True).stdout


def _funcs(src):
    tree = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}


def rng_untouched_by_import():
    code = ('import random, numpy as np, torch, pickle, hashlib\n'
            'np.random.seed(123); torch.manual_seed(123); random.seed(123)\n'
            'h = lambda: hashlib.sha256(pickle.dumps((np.random.get_state(), torch.get_rng_state().numpy().tobytes(), '
            'random.getstate()))).hexdigest()\n'
            'a = h()\nimport algorithms.solver.global_aggregator, utils.prism\nprint(a == h())\n')
    p = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True)
    return p.stdout.strip().endswith('True'), (p.stderr.strip().splitlines() or [''])[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='c9cdb5e')
    ap.add_argument('--logs', nargs='*', default=None)
    a = ap.parse_args()
    ok = True
    print(f'base {a.base}: {git("log", "-1", "--format=%h %s", a.base).strip()}')
    print(f'current HEAD: {git("log", "-1", "--format=%h %s").strip()} (working tree compared, uncommitted changes included)')

    print('\na) files on the original code path, git diff vs base:')
    for f in UNCHANGED:
        d = git('diff', a.base, '--stat', '--', f).strip()
        good = d == ''
        ok &= good
        print(f'   {f:45s} {"empty (identical)" if good else "CHANGED: " + d.splitlines()[-1]}')

    print(f'\nb) {AGG}:')
    old = git('show', f'{a.base}:{AGG}')
    new = (REPO / AGG).read_text()
    prefix = new.startswith(old)
    print(f'   base file is a prefix of the current file (append-only): {prefix}; '
          f'{len(old.splitlines())} base lines, {len(new.splitlines()) - len(old.splitlines())} lines appended')
    fo, fn = _funcs(old), _funcs(new)
    for f in AGG_FUNCS:
        same = f in fo and fo.get(f) == fn.get(f)
        ok &= same
        print(f'   {f:32s} source identical: {same}')
    rng_ok, err = rng_untouched_by_import()
    print(f'   importing the appended FedPRISM code leaves the numpy/torch/python RNG states unchanged: {rng_ok}'
          + ('' if rng_ok else f' ({err})'))
    ok &= prefix and rng_ok

    print('\nc) main.py, diff vs base (added lines only?):')
    diff = git('diff', '-U0', a.base, '--', 'main.py')
    removed = [l for l in diff.splitlines() if l.startswith('-') and not l.startswith('---')]
    added = [l for l in diff.splitlines() if l.startswith('+') and not l.startswith('+++')]
    for l in diff.splitlines():
        if l.startswith('@@'):
            print('   ' + l)
    print(f'   {len(added)} lines added, {len(removed)} base lines removed or changed'
          + ('' if not removed else ': ' + ' | '.join(removed[:5])))
    ok &= not removed

    print('\nd) resolved config of the original arm vs the Fed-HeLLo paper config it inherits from:')
    try:
        from mmengine.config import Config
        paper = Config.fromfile(str(REPO / PAPER)).to_dict()
        for s in CONFIRM:
            p = REPO / 'config/experiments/fedprism_cp10' / s / 'cp10_fedhello_original.yaml'
            if not p.exists():
                print(f'   {s}: no cp10_fedhello_original.yaml')
                continue
            c = Config.fromfile(str(p)).to_dict()
            diff_keys = sorted(k for k in set(c) | set(paper) if c.get(k) != paper.get(k))
            shown = [f'{k}={c.get(k)!r} (paper {paper.get(k)!r})' for k in diff_keys if not k.startswith(('prism_', 'fix_'))]
            n_pf = sum(k.startswith(('prism_', 'fix_')) for k in diff_keys)
            print(f'   {s}: ' + '; '.join(shown) + f'; plus {n_pf} prism_*/fix_* keys (not read by the original engine)')
    except ImportError as e:
        print(f'   skipped ({e})')

    if a.logs is not None:
        print('\ne) fedhello_original runs found (run_meta.json):')
        n = 0
        for d in a.logs:
            for m in sorted(Path(d).rglob('run_meta.json')):
                meta = json.loads(m.read_text())
                if meta.get('engine') != 'original':
                    continue
                n += 1
                c = meta.get('config', {})
                print(f'   {m.parent}: seed {c.get("seed")}, round {c.get("round")}, config {c.get("config_name")}, '
                      f'GPU {meta.get("gpu")}, host {meta.get("hostname")}, job {meta.get("slurm_job_id")}')
        print(f'   {n} run(s)')
    print(f'\nV8: {"PASS" if ok else "FAIL"} (a: original-path files identical; b: aggregator append-only, '
          f'original functions identical, import draws no RNG; c: main.py adds lines only)')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
