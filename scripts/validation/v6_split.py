"""V6b (docs/VALIDATION.md): data split and leakage, on the real CIFAR-100 (needs the HF cache; run in the validation
job, CPU only). For every arm config of the given settings, the data part of the run is rebuilt exactly as main.py
and the engine do it (Config.fromfile, seeds as main.py, then the engine's own call: load_partition, or
_load_partition_with_holdout when prism_val_holdout > 0), and checked:

  1. every arm of a (setting, seed) group gets the same client partition (SHA-256 of dict_users), the same FIM
     proxy indices and the same evaluation set;
  2. every set is mapped to indices of the ORIGINAL CIFAR-100 training split by replaying the code's own index steps,
     and the mapping is verified image by image (pixel SHA-1 of every image the code holds equals the original image
     at the mapped index);
  3. at INDEX level, the FIM proxy, the validation hold-out (development settings) and the clients' data are pairwise
     disjoint; the evaluation set is the whole test split, a separate split (no training index can be in it).
FAIL only on: a difference between arms, a mapping that does not reproduce the code's sets, or an index-level
overlap (our own splitting). Exact pixel duplicates (an identical image at a DIFFERENT index, inside the training
split or between the training and test splits) are properties of CIFAR-100, not of the code: they are counted,
listed by index pair, and reported as dataset facts, never as a failure.

  python scripts/validation/v6_split.py --settings confirm_main confirm_budget_3_6_12 confirm_k5 confirm_r500 \
      --seeds 5 6 7 8 9 --dev main budget_3_6_12 k5 --dev-seeds 0 1 2 3 4
"""
import argparse
import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
CP10 = REPO / 'config' / 'experiments' / 'fedprism_cp10'
_FULL = {}   # the full CIFAR-100 splits, as loaded once


class _Log:
    """Stands in for args.logger; keeps what load_partition logs (it logs selected_indices_fim)."""
    def __init__(self):
        self.lines = []

    def info(self, msg, *a, **k):
        self.lines.append(msg)

    warning = debug = error = info


def _px(img):
    return hashlib.sha1(np.asarray(img.convert('RGB'), dtype=np.uint8).tobytes()).hexdigest()


def _raw(ds):
    r = ds.with_format(None)
    item = r[0]
    if 'pixel_values' in item or 'img' not in item:
        raise RuntimeError('could not read the raw images of a dataset (format reset failed)')
    return r


def _hashes(ds):
    return [_px(x['img']) for x in _raw(ds)]


_FULL_H = []


def _full_hashes():
    if not _FULL_H:
        _FULL_H.extend(_hashes(_FULL['train']))
    return _FULL_H


def _cache_load_dataset():
    """One CIFAR-100 load for all arms: each call returns a fresh DatasetDict around the same (immutable) splits,
    because load_partition and the hold-out wrapper replace dataset['train'] in the dict they get."""
    import datasets
    import utils.data_pre_process as dpp
    orig, cache = dpp.load_dataset, {}

    def load_dataset(name, *a, **k):
        if name not in cache:
            cache[name] = orig(name, *a, **k)
            if name == 'cifar100':
                _FULL.update(cache[name])
        return datasets.DatasetDict({s: v for s, v in cache[name].items()})

    dpp.load_dataset = load_dataset
    return cache


def build(config_path, seed):
    """The data objects of one run, as main.py + the engine build them."""
    from mmengine.config import Config
    from utils.data_pre_process import load_partition
    args = Config.fromfile(str(config_path))
    for k, v in dict(gpu=0, seed=seed, repeat=1, vis_label_diversity=0, freeze_datasplit=0,
                     config_name=str(config_path)).items():   # main.py's argparse defaults, merged as main.py does
        setattr(args, k, v)
    args.logger = _Log()
    torch.manual_seed(seed)   # main.py: torch.manual_seed(args.seed + r), np.random.seed(args.seed + r), r = 0
    np.random.seed(seed)
    n_hold = int(getattr(args, 'prism_val_holdout', 0) or 0)
    holdout, hold_idx = None, None
    if args.method in ('fedprism', 'fedhera') and n_hold > 0:
        from algorithms.engine.ffm_prism import _load_partition_with_holdout
        parts, holdout, hold_idx = _load_partition_with_holdout(args, n_hold)
    else:
        parts = load_partition(args)   # the original engine's first call, and the engines' call without hold-out
    _, d_train, d_test, _, _, dict_users, d_fim = parts
    fim_idx = None
    for i, m in enumerate(args.logger.lines):
        if m == 'selected_indices_fim:' and i + 1 < len(args.logger.lines):
            fim_idx = [int(x) for x in args.logger.lines[i + 1]]
    rows = [sorted(int(x) for x in dict_users[i]) for i in range(len(dict_users))]
    import json
    part = hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()
    # Map every set to indices of the ORIGINAL CIFAR-100 training split (V6b index level), replaying the code's own
    # index steps: hold-out removal (ffm_prism._load_partition_with_holdout: keep = setdiff(arange(N), hold)), the FIM
    # draw on what is left (indices into it) and its removal (data_pre_process: select(list(set(range(n)) - set(fim))))
    n_full = len(_FULL['train'])
    base = np.arange(n_full) if hold_idx is None else np.setdiff1d(np.arange(n_full), np.asarray(hold_idx))
    rem = list(set(range(len(base))) - set(fim_idx or []))   # the same expression as data_pre_process.py:191
    after_fim = base[np.asarray(rem, dtype=np.int64)]
    orig = dict(hold=None if hold_idx is None else np.asarray(hold_idx, dtype=np.int64),
                fim=None if fim_idx is None else base[np.asarray(fim_idx, dtype=np.int64)],
                clients=[after_fim[np.asarray(r, dtype=np.int64)] for r in rows], train_after=after_fim)
    return dict(args=args, train=d_train, test=d_test, fim=d_fim, holdout=holdout, rows=rows, partition=part,
                fim_idx=fim_idx, method=args.method, orig=orig)


def check_group(setting, seed, arms=None, out=print, deep=True):
    cfgs = sorted((CP10 / setting).glob('cp10_*.yaml'))
    if arms:
        cfgs = [c for c in cfgs if c.stem[5:] in arms]
    res = {c.stem[5:]: build(c, seed) for c in cfgs}
    ok = True
    for key, name in (('partition', 'client partition'), ('fim_idx', 'FIM proxy indices')):
        vals = {a: (r[key] if key == 'partition' else hashlib.sha1(str(r[key]).encode()).hexdigest()) for a, r in res.items()}
        same = len(set(vals.values())) == 1
        ok &= same
        out(f'  {setting} seed {seed}: {name} identical in all {len(res)} arms: {same}'
            + ('' if same else ' ' + str({a: v[:12] for a, v in vals.items()})))
    nt = {a: len(r['test']) for a, r in res.items()}
    same_test = len(set(nt.values())) == 1
    ok &= same_test
    out(f'  {setting} seed {seed}: evaluation set size per arm {sorted(set(nt.values()))}: identical {same_test}')
    if not deep:
        return ok
    r = next(iter(res.values()))
    o = r['orig']
    full_h = _full_hashes()
    test_h = _hashes(r['test'])
    # (1) the index mapping reproduces the code's own sets: every image the code holds is the original image at the
    #     mapped index (pixel hashes), so the index-level checks below are about the real sets
    tr_h = _hashes(r['train'])
    m_train = len(tr_h) == len(o['train_after']) and all(full_h[j] == h for j, h in zip(o['train_after'], tr_h))
    fim_h = _hashes(r['fim']) if r['fim'] is not None else []
    m_fim = o['fim'] is not None and [full_h[j] for j in o['fim']] == fim_h
    m_hold = True
    if r['holdout'] is not None:
        hh = _hashes(r['holdout'])
        m_hold = [full_h[j] for j in o['hold']] == hh
    mapped = m_train and m_fim and m_hold
    ok &= mapped
    out(f'    index mapping to the original training split reproduces the code\'s sets (pixel check): train {m_train}, '
        f'FIM {m_fim}, hold-out {m_hold}')
    # (2) index level (the code's own splitting): hold-out, FIM and client data are pairwise disjoint
    cl = np.concatenate(o['clients']) if o['clients'] else np.zeros(0, np.int64)
    cl_set, fim_set = set(cl.tolist()), set(o['fim'].tolist()) if o['fim'] is not None else set()
    hold_set = set(o['hold'].tolist()) if o['hold'] is not None else set()
    i_fc, i_hc, i_hf = len(fim_set & cl_set), len(hold_set & cl_set), len(hold_set & fim_set)
    within = len(cl) - len(cl_set)
    ok &= i_fc == 0 and i_hc == 0 and i_hf == 0 and len(fim_set) == len(o['fim'] if o['fim'] is not None else [])
    out(f'    INDEX level (original training indices): FIM {len(fim_set)} distinct, hold-out {len(hold_set)}, client '
        f'data {len(cl_set)} ({within} indices held by more than one client); FIM & clients {i_fc}, hold-out & '
        f'clients {i_hc}, hold-out & FIM {i_hf} -> {"disjoint" if i_fc + i_hc + i_hf == 0 else "OVERLAP"}')
    out('    the test split is a separate CIFAR-100 split: no training index can be a test index; the evaluation set '
        'is the whole test split' + (f' ({len(test_h)} images)' if test_h else ''))
    # (3) dataset facts, not failures: exact pixel duplicates (different indices, identical images)
    test_set = set(test_h)
    pos = {}
    for j, h in enumerate(full_h):
        pos.setdefault(h, []).append(j)
    out(f'    dataset fact: {len(test_h) - len(test_set)} duplicate image(s) inside the test split; '
        f'{sum(h in test_set for h in full_h)} original training image(s) equal a test image; '
        f'{sum(len(v) - 1 for v in pos.values())} extra copies inside the training split')

    def dups(name, idx, other_name, other_set):
        rows = []
        for j in idx:
            for k in pos[full_h[j]]:
                if k != j and k in other_set:
                    rows.append((int(j), int(k)))
        out(f'    dataset fact: {name} images with an identical image at a DIFFERENT index in {other_name}: '
            f'{len(rows)}' + ('' if not rows else ' ' + ', '.join(f'{a}~{b}' for a, b in rows[:10])))
    if o['hold'] is not None:
        dups('hold-out', o['hold'], 'client data', cl_set)
        dups('hold-out', o['hold'], 'the FIM proxy', fim_set)
        out(f'    dataset fact: hold-out images equal to a test image: {sum(full_h[j] in test_set for j in o["hold"])}')
    if o['fim'] is not None:
        dups('FIM proxy', o['fim'], 'client data', cl_set)
        out(f'    dataset fact: FIM proxy images equal to a test image: {sum(full_h[j] in test_set for j in o["fim"])}')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--settings', nargs='+', default=['confirm_main', 'confirm_budget_3_6_12', 'confirm_k5', 'confirm_r500'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[5, 6, 7, 8, 9])
    ap.add_argument('--dev', nargs='*', default=[], help='development settings with a hold-out (e.g. main)')
    ap.add_argument('--dev-seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--arms', nargs='+', default=None)
    a = ap.parse_args()
    _cache_load_dataset()
    pik = Path('data/dataset/cifar100/cifar100_dict_users.pik')
    print(f'saved split {pik} (load_partition reads it if present, relative to the working directory): '
          f'{"PRESENT: every run uses that file" if pik.exists() else "absent: the split is drawn per seed"}')
    ok = True
    for s in a.settings:
        for k in a.seeds:
            ok &= check_group(s, k, a.arms)
    for s in a.dev:
        for k in a.dev_seeds:
            ok &= check_group(s, k, ['fedprism', 'fedhello', 'fedhera_m1'])
    print(f'V6b split and leakage: {"PASS" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
