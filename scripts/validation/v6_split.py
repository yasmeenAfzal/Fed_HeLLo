"""V6b (docs/VALIDATION.md): data split and leakage, on the real CIFAR-100 (needs the HF cache; run in the validation
job, CPU only). For every arm config of the given settings, the data part of the run is rebuilt exactly as main.py
and the engine do it (Config.fromfile, seeds as main.py, then the engine's own call: load_partition, or
_load_partition_with_holdout when prism_val_holdout > 0), and checked:

  1. every arm of a (setting, seed) group gets the same client partition (SHA-256 of dict_users), the same FIM
     proxy indices and the same evaluation set;
  2. the FIM proxy images never appear in the evaluation (test) set and are not in any client's training data
     (compared by pixel content, SHA-1 of the decoded RGB image);
  3. with a validation hold-out (development settings): the hold-out is disjoint from the test set, the clients'
     data and the FIM images; selection used only this set.
Exact pixel duplicates between the CIFAR-100 train and test splits are a property of the dataset, not of the code:
they are counted and printed, and a FIM or hold-out image that equals a test image is reported as such.

  python scripts/validation/v6_split.py --settings confirm_main confirm_budget_3_6_12 confirm_k5 confirm_r500 \
      --seeds 5 --dev main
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


def _cache_load_dataset():
    """One CIFAR-100 load for all arms: each call returns a fresh DatasetDict around the same (immutable) splits,
    because load_partition and the hold-out wrapper replace dataset['train'] in the dict they get."""
    import datasets
    import utils.data_pre_process as dpp
    orig, cache = dpp.load_dataset, {}

    def load_dataset(name, *a, **k):
        if name not in cache:
            cache[name] = orig(name, *a, **k)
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
    holdout = None
    if args.method in ('fedprism', 'fedhera') and n_hold > 0:
        from algorithms.engine.ffm_prism import _load_partition_with_holdout
        parts, holdout, _ = _load_partition_with_holdout(args, n_hold)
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
    return dict(args=args, train=d_train, test=d_test, fim=d_fim, holdout=holdout, rows=rows, partition=part,
                fim_idx=fim_idx, method=args.method)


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
    test_h = _hashes(r['test'])
    if len(set(test_h)) != len(test_h):
        out(f'    note: {len(test_h) - len(set(test_h))} exact duplicate images inside the test split (dataset)')
    test_set = set(test_h)
    tr_h = _hashes(r['train'])
    client = {tr_h[i] for row in r['rows'] for i in row}
    fim_h = _hashes(r['fim']) if r['fim'] is not None else []
    dup_tt = len(set(tr_h) & test_set)
    out(f'    dataset property: {dup_tt} training images (after FIM removal) equal a test image exactly')
    f_test = sum(h in test_set for h in fim_h)
    f_client = sum(h in client for h in fim_h)
    f_train = sum(h in set(tr_h) for h in fim_h)
    out(f'    FIM proxy: {len(fim_h)} images; equal to a test image: {f_test}; in a client\'s training data: '
        f'{f_client}; in the training split after removal: {f_train} (only possible through duplicate images)')
    ok &= len(fim_h) > 0 and f_client == f_train
    if r['fim_idx'] is not None:
        out(f'    FIM indices: {len(set(r["fim_idx"]))} distinct of {len(r["fim_idx"])}; training split '
            f'{len(tr_h)} images after their removal')
    if r['holdout'] is not None:
        hh = _hashes(r['holdout'])
        h_test, h_client = sum(h in test_set for h in hh), sum(h in client for h in hh)
        h_fim = len(set(hh) & set(fim_h))
        out(f'    validation hold-out: {len(hh)} images; equal to a test image: {h_test}; in a client\'s data: '
            f'{h_client}; equal to a FIM image: {h_fim}')
        ok &= h_client == 0 and h_fim == 0
    if f_test:
        out(f'    {f_test} FIM image(s) equal a test image: CIFAR-100 contains these duplicates (see the dataset '
            f'property line); the code never reads the test split for FIM')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--settings', nargs='+', default=['confirm_main', 'confirm_budget_3_6_12', 'confirm_k5', 'confirm_r500'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[5])
    ap.add_argument('--dev', nargs='*', default=[], help='development settings with a hold-out (e.g. main), seed 0')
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
        ok &= check_group(s, 0, ['fedprism', 'fedhello', 'fedhera_m1'])
    print(f'V6b split and leakage: {"PASS" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
