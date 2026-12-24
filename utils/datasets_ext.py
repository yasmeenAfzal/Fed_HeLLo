"""Stage C datasets (CP-10d 0030, docs/STAGE_C.md): LEDGAR, DomainNet-121, Natural Instructions and Dolly-15k next to
CIFAR-100, for every engine.

  - CIFAR-100 and LEDGAR: the ORIGINAL utils.data_pre_process.load_partition (never modified) builds the data, the FIM
    proxy set and the partition, exactly as for the original-engine runs. Only the client view changes: the original
    DatasetSplit returns `image, label = dataset[idx]` for every non-CIFAR dataset and cannot iterate the tokenized
    LEDGAR set, so DatasetSplitExt returns the dict the collate function expects (as Fed-pilot's DatasetSplit).
  - DomainNet-121, Natural Instructions, Dolly-15k: not in the public Fed-HeLLo code. This module follows the
    authors' later public code (TNI-playground/FedFM, Fed-pilot/utils/data_pre_process.py, commit
    8e503faf703eba105222322f114c2470b6e8b784: the domainnet121, natural_instruction and dolly15k branches), loading
    the same hub datasets with datasets.load_dataset (HF_HOME cache, filled once by scripts/data/prepare_stage_c.py;
    compute nodes run with HF_DATASETS_OFFLINE=1), with these documented differences (docs/STAGE_C.md, Deviations):
      * proxy (FIM) set of the paper's size (1000 / 50 / 50) instead of the per-setting sizes in the code, drawn as
        the code draws it (np.random.choice over the training set, removed from it);
      * instruction categories are numbered in sorted order (the code numbers them in Python set order, which
        changes with PYTHONHASHSEED from run to run);
      * no dict_users pickle (freeze_datasplit is ignored): the partition is recomputed every run.
Splits (paper, section V-A): "IID"; "k/1.0" = pathological, k classes per client, Dirichlet(1.0) quantities
(noniid_type pathological, pat_num_cls k, partition_mode dir); "k/D1" = k classes per client, one domain per class
(DomainNet-121; the authors' partitioner always runs in domain mode for this dataset). Instruction data use the task
category as the class.

Tests only: STAGE_C_LOCAL=<dir> makes the hub loads read <dir>/<name> (datasets.save_to_disk) instead, so the whole
pipeline runs offline on small real datasets; nothing else changes.
"""
import os

import numpy as np
import torch

EXT_DATASETS = ('ledgar', 'domainnet121', 'natural_instruction', 'dolly15k')
NEW_LOADERS = ('domainnet121', 'natural_instruction', 'dolly15k')   # not in the original load_partition
LLM_DATASETS = ('natural_instruction', 'dolly15k')
FIM_SIZE = {'cifar100': 100, 'ledgar': 50, 'domainnet121': 1000, 'natural_instruction': 50, 'dolly15k': 50}
LLM_MODELS = ('datajuicer/LLaMA-1B-dj-refine-150B', 'facebook/opt-1.3b')
HUB = {'domainnet121': 'TNILab/DomainNet_FL', 'natural_instruction': 'TNILab/Natural_Instruction_FL',
       'ledgar': 'lex_glue', 'cifar100': 'cifar100'}
DOLLY_FILES = {'train': os.path.join('data', 'dataset', 'dolly15k', 'train_data.json'),   # the authors' paths
               'test': os.path.join('data', 'dataset', 'dolly15k', 'test_data.json')}
CUTOFF_LEN = 512   # as the authors' tokenize(cutoff_len=512)
ALPACA = {   # templates/alpaca.json of the authors' code (Alpaca-LoRA)
    'prompt_input': "Below is an instruction that describes a task, paired with an input that provides further "
                    "context. Write a response that appropriately completes the request.\n\n### Instruction:\n"
                    "{instruction}\n\n### Input:\n{input}\n\n### Response:\n",
    'prompt_no_input': "Below is an instruction that describes a task. Write a response that appropriately completes "
                       "the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n",
}


def task_kind(args):
    if args.dataset in LLM_DATASETS:
        return 'causal_lm'
    if args.dataset == 'ledgar':
        return 'text_cls'
    return 'image'


def _local_root():
    return os.environ.get('STAGE_C_LOCAL') or None


PREFETCH_HINT = ('run `python scripts/stage_c/prefetch.py` on the login node (internet) with the same HF_HOME, '
                 'then resubmit')


class NotInCache(RuntimeError):
    """A Stage C dataset is not in the HF cache (compute jobs never download)."""


def _cached_builder_dirs(name, cache_dir=None):
    """[(config_id, version, hash, path)] of the prepared copies of hub dataset `name` in the datasets cache, in the
    layout datasets 2.18 writes when it downloads (builder._relative_data_dir): <namespace>___<snake_case(name)>/
    <config>/<version>/<hash>/dataset_info.json; the un-snake-cased folder name is accepted too."""
    import glob
    from datasets import config as dcfg
    from datasets.naming import camelcase_to_snakecase
    root = os.path.expanduser(str(cache_dir or dcfg.HF_DATASETS_CACHE))
    ns, base = name.split('/', 1) if '/' in name else (None, name)
    folders = []
    for b in (camelcase_to_snakecase(base), base):
        f = os.path.join(root, f'{ns}___{b}' if ns else b)
        if f not in folders:
            folders.append(f)
    out = []
    for f in folders:
        for info in glob.glob(os.path.join(glob.escape(f), '*', '*', '*', 'dataset_info.json')):
            d = os.path.dirname(info)
            h, v, c = d.split(os.sep)[-1], d.split(os.sep)[-2], d.split(os.sep)[-3]
            out.append((c, v, h, d))
    return out, folders


def _load_prepared(name, config_name=None, split=None, keep_in_memory=None, cache_dir=None):
    """Load a hub dataset that datasets has already downloaded and prepared, from its cache folder, with datasets' own
    Cache builder at that folder's exact config / version / hash (CP-10d 0038). Needed because the offline path of
    datasets 2.18 cannot find two kinds of copies that its online path writes (both reproduced in
    tests/test_prefetch.py with datasets' own Parquet builder):
      * a repo whose name is not snake_case (TNILab/DomainNet_FL, TNILab/Natural_Instruction_FL): online it writes
        TNILab___domain_net_fl/, offline it looks for TNILab___DomainNet_FL/ -> "Couldn't reach the Hugging Face Hub";
      * a load without a config name of a repo whose only config is not 'default' (cifar100: config 'cifar100'):
        offline it looks for config 'default' -> "Available configs in the cache: ['cifar100']".
    The arrow files, the dataset info and the fingerprint are those of the online load. With several copies, the most
    recently written one of the requested config (or, without a config name, of the only config, else 'default')."""
    from datasets.packaged_modules.cache.cache import Cache
    from datasets.naming import camelcase_to_snakecase
    found, folders = _cached_builder_dirs(name, cache_dir)
    configs = sorted({c for c, _, _, _ in found})
    if config_name is not None:
        pick = config_name
    elif len(configs) == 1:
        pick = configs[0]
    else:
        pick = 'default' if 'default' in configs else None
    cands = [x for x in found if x[0] == pick]
    if not cands:
        raise FileNotFoundError(f'no prepared copy of {name} (config {config_name or "?"}) under {folders}; '
                                f'configs in the cache: {configs}')
    c, v, h, d = max(cands, key=lambda x: os.path.getmtime(x[3]))
    builder = Cache(cache_dir=os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(d)))),
                    dataset_name=camelcase_to_snakecase(name.split('/')[-1]), repo_id=name, config_name=c,
                    version=v, hash=h)
    if os.path.normpath(builder.cache_dir) != os.path.normpath(d):
        raise FileNotFoundError(f'cache layout of {name} not understood: {builder.cache_dir} != {d}')
    return builder.as_dataset(split=split, in_memory=bool(keep_in_memory))


def cache_only_load(name, *a, **k):
    """datasets.load_dataset from the HF cache only (CP-10d 0038): datasets' offline switch is on for the call,
    whatever the environment, so a job never tries the network. If datasets' own offline lookup misses a copy that is
    there (_load_prepared: datasets 2.18 offline-path bugs), that copy is loaded; a missing item raises NotInCache
    naming scripts/stage_c/prefetch.py."""
    import datasets
    from datasets import config as dcfg
    prev = dcfg.HF_DATASETS_OFFLINE
    dcfg.HF_DATASETS_OFFLINE = True
    try:
        try:
            return datasets.load_dataset(name, *a, **k)
        except (ConnectionError, FileNotFoundError, ValueError) as e:
            first = e
        if name in ('json', 'parquet', 'csv', 'text', 'arrow', 'imagefolder') or os.path.exists(name):
            err = first                      # local files: nothing else to look for
        else:
            cfg = a[0] if a else k.get('name')
            extra = set(k) - {'name', 'split', 'keep_in_memory', 'cache_dir'}
            if len(a) > 1 or extra:
                err = first                  # data_files / revision / ... : only datasets' own lookup applies
            else:
                try:
                    return _load_prepared(name, cfg, k.get('split'), k.get('keep_in_memory'), k.get('cache_dir'))
                except (FileNotFoundError, ValueError) as e2:
                    err = e2
        call = ', '.join([repr(name)] + [repr(x) for x in a] + [f'{kk}={v!r}' for kk, v in k.items()])
        raise NotInCache(f'load_dataset({call}) is not in the HF cache (HF_HOME={os.environ.get("HF_HOME")}): '
                         f'{PREFETCH_HINT}. (datasets: {type(first).__name__}: {first}; cache folders: {err})') from first
    finally:
        dcfg.HF_DATASETS_OFFLINE = prev


def hub_load(name, *a, **k):
    """datasets.load_dataset for the Stage C hub ids, from the HF cache only (cache_only_load); with STAGE_C_LOCAL set
    (tests), load_from_disk of <STAGE_C_LOCAL>/<short name> instead (a DatasetDict with the same splits and columns)."""
    import datasets
    root = _local_root()
    if root is None:
        return cache_only_load(name, *a, **k)
    short = {v: key for key, v in HUB.items()}.get(name, name)
    if name == 'json':
        short = 'dolly15k'
    ds = datasets.load_from_disk(os.path.join(root, short))
    split = k.get('split')
    if name == 'json':   # the authors call load_dataset("json", data_files=<file>, split="train") once per file
        f = k.get('data_files')
        return ds['test' if f == DOLLY_FILES['test'] else 'train']
    return ds[split] if split else ds


def alpaca_prompt(instruction, inp=None, output=None):
    p = ALPACA['prompt_input'].format(instruction=instruction, input=inp) if inp else \
        ALPACA['prompt_no_input'].format(instruction=instruction)
    return p + output if output else p


class DatasetSplitExt(torch.utils.data.Dataset):
    """Fed-pilot's DatasetSplit for the Stage C datasets; CIFAR-100 behaves exactly as the original DatasetSplit."""

    def __init__(self, dataset, idxs, args):
        self.dataset, self.idxs, self.args = dataset, list(idxs), args

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        name = self.args.dataset
        if name == 'cifar100':
            d = self.dataset[int(self.idxs[item])]
            return d['img'], d['fine_label'], d['pixel_values']
        if name == 'domainnet121':
            d = self.dataset[int(self.idxs[item])]
            return d['image'], d['label'], d['pixel_values']
        if name == 'ledgar':
            d = self.dataset[int(self.idxs[item])]
            return {k: d[k] for k in ('input_ids', 'labels', 'token_type_ids', 'attention_mask')}
        if name in LLM_DATASETS:
            d = self.dataset[int(self.idxs[item])]
            return {k: d[k] for k in ('input_ids', 'attention_mask', 'labels')}
        image, label = self.dataset[self.idxs[item]]
        return image, label


def fim_size(args, name):
    """The paper's proxy size; stage_c_fim_size overrides it (tests with tiny datasets only)."""
    return int(getattr(args, 'stage_c_fim_size', None) or FIM_SIZE[name])


def _fim_split(train, n):
    """The authors' proxy draw: n indices by np.random.choice over the training set, removed from it."""
    sel = list(np.random.choice(list(range(len(train))), n, replace=False))
    keep = list(set(range(len(train))) - set(sel))   # the authors' order (a set), kept as is
    return train.select(keep), train.select(sel)


def _partition(args, labels, domains=None):
    """As the authors' branches: IID, or the pathological ClassWisePartitioner with RandomState(2); DomainNet-121 always
    passes the domains (the partitioner's domain mode, one domain per (client, class) share)."""
    from utils.data_pre_process import iid
    from utils.noniid_patitioner import ClassWisePartitioner
    if args.iid:
        return iid(labels, args.num_users)
    if args.noniid_type != 'pathological':
        raise NotImplementedError(f'noniid_type {args.noniid_type} is not used by the Stage C settings')
    if args.dataset == 'domainnet121':
        least = 2 if args.pat_num_cls > 3 else 1
        if len(labels) > 1e5:
            raise ValueError("the authors' domain partitioner runs only for <= 1e5 training samples (above that its "
                             "domain iterator is undefined); see docs/STAGE_C.md")
        split = ClassWisePartitioner(rng=np.random.RandomState(2), n_class_per_share=args.pat_num_cls,
                                     min_n_sample_per_share=least,
                                     n_domain_per_share=getattr(args, 'num_domain_per_client', 1), verbose=False)
        idx, _ = split(list(labels), args.num_users, return_user_ids_by_class=True, domains=list(domains),
                       log=lambda *a, **k: None)
    else:
        split = ClassWisePartitioner(rng=np.random.RandomState(2), n_class_per_share=args.pat_num_cls,
                                     min_n_sample_per_share=0, partition_mode=args.partition_mode, verbose=False)
        idx, _ = split(list(labels), args.num_users, return_user_ids_by_class=True, log=lambda *a, **k: None)
    return {i: set(int(x) for x in v) for i, v in enumerate(idx)}


def _domainnet(args, n_holdout=0):
    """As the authors' domainnet121 branch (ViT transforms with (h, w) resize; 121 classes).
    CP-10d 0052 (step L, docs/SWEEP_D.md): n_holdout > 0 removes a fixed, class-stratified validation hold-out from the
    training set first (ffm_prism.holdout_indices: n_holdout / 121 images per class, the validation generator), and
    returns it as a 5th value with the test transform. The proxy draw and the partition then run on the rest."""
    from torchvision.transforms import Compose, Normalize, RandomHorizontalFlip, RandomResizedCrop, Resize, ToTensor
    from transformers import AutoImageProcessor
    ds = hub_load(HUB['domainnet121'], keep_in_memory=True)
    args.labels = ds['train'].features['label'].names
    args.label2id = {l: i for i, l in enumerate(args.labels)}
    args.id2label = {i: l for i, l in enumerate(args.labels)}
    proc = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')
    hw = (proc.size['height'], proc.size['width'])
    norm = Normalize(mean=proc.image_mean, std=proc.image_std)
    tr = Compose([RandomResizedCrop(hw), RandomHorizontalFlip(), ToTensor(), norm])
    te = Compose([Resize(hw), ToTensor(), norm])

    def ptr(b):
        b['pixel_values'] = [tr(im.convert('RGB')) for im in b['image']]
        return b

    def pte(b):
        b['pixel_values'] = [te(im.convert('RGB')) for im in b['image']]
        return b
    full = ds['train']
    held = None
    if n_holdout:
        from algorithms.engine.ffm_prism import holdout_indices
        idx = holdout_indices(full['label'], int(n_holdout), len(args.labels))
        keep = np.setdiff1d(np.arange(len(full)), idx)
        held = (full.select(idx.tolist()).with_transform(pte), idx)
        full = full.select(keep.tolist())
    train, fim = _fim_split(full, fim_size(args, 'domainnet121'))
    args.num_classes = 121 if len(args.labels) == 121 else len(args.labels)
    dict_users = _partition(args, train['label'], train['domain'])
    out = (train.with_transform(ptr), ds['test'].with_transform(pte), fim.with_transform(pte), dict_users)
    return out + (held,) if n_holdout else out


def uniform_holdout(n_total, n_holdout):
    """CP-10d 0052 (LEDGAR / NI / Dolly short-horizon lr rule, docs/SWEEP_D.md amendment 2026-12-24): a fixed uniform
    validation hold-out of n_holdout training rows, drawn with the validation generator (VAL_HOLDOUT_SEED, round 0,
    'validation'); uniform rather than class-stratified because the smallest classes / categories are not known to
    have n_holdout / n_classes rows. Sorted index array."""
    from algorithms.engine.ffm_prism import VAL_HOLDOUT_SEED
    from utils.prism import make_generator
    if not 0 < int(n_holdout) < int(n_total):
        raise ValueError(f'prism_val_holdout {n_holdout} must be in (0, {n_total})')
    g = make_generator(VAL_HOLDOUT_SEED, 0, 'validation')
    return np.sort(g.choice(int(n_total), int(n_holdout), replace=False))


def _instruction(args, name, n_holdout=0):
    """As the authors' natural_instruction / dolly15k branches: Alpaca prompt, cutoff 512, no padding,
    train_on_inputs True (labels = input ids). Rows also keep 'prompt' (the prompt without the response) and
    'reference' (the response) for generation-based ROUGE-L (utils/eval_ext.py).
    CP-10d 0052: n_holdout > 0 removes uniform_holdout rows from the training set first and returns them (mapped as
    the test set) and their indices as a 5th value."""
    from transformers import AutoTokenizer
    if name == 'natural_instruction':
        full = hub_load(HUB[name])
        train, test = full['train'], full['test']
        inp, out = 'input', 'output'
    else:
        train = hub_load('json', data_files=DOLLY_FILES['train'], split='train')
        test = hub_load('json', data_files=DOLLY_FILES['test'], split='train')
        inp, out = 'context', 'response'
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token_id = 0
    tok.padding_side = 'left'
    args.tokenizer = tok

    def f(ex):
        r = tok(alpaca_prompt(ex['instruction'], ex[inp], ex[out]), padding=False, truncation=True,
                max_length=CUTOFF_LEN, return_tensors=None)
        r['labels'] = list(r['input_ids'])
        r['prompt'] = alpaca_prompt(ex['instruction'], ex[inp])
        r['reference'] = ex[out]
        return r
    held = None
    if n_holdout:
        idx = uniform_holdout(len(train), n_holdout)
        held = (train.select(idx.tolist()), idx)
        train = train.select(np.setdiff1d(np.arange(len(train)), idx).tolist())
    train, fim = _fim_split(train, fim_size(args, name))
    cats = sorted(set(train['category']))
    labels = [cats.index(c) for c in train['category']]
    args.num_classes = len(cats)
    tr, te, fi = (x.map(f) for x in (train, test, fim))
    res = (tr, te, fi, _partition(args, labels))
    return res + ((held[0].map(f), held[1]),) if n_holdout else res


def ledgar_with_holdout(args, n_holdout):
    """CP-10d 0052: the unchanged LEDGAR branch of utils.data_pre_process.load_partition (through load_partition_ext)
    on the training split minus uniform_holdout rows; the held rows are tokenised exactly as that branch does
    (bert-base-uncased, lower case, max_length 512 padding, labels = label) and set to torch format.
    Returns (load_partition result, held dataset, indices)."""
    import utils.data_pre_process as dpp
    from transformers import AutoTokenizer
    held = {}
    inner = dpp.load_dataset

    def wrap(load):
        def f(name, *a, **k):
            ds = load(name, *a, **k)
            if name == 'lex_glue' and k.get('split') == 'train' and 'val' not in held:
                idx = uniform_holdout(len(ds), n_holdout)
                held['val'], held['idx'] = ds.select(idx.tolist()), idx
                ds = ds.select(np.setdiff1d(np.arange(len(ds)), idx).tolist())
            return ds
        return f
    orig_cache, orig_hub = cache_only_load, hub_load
    g = globals()
    g['cache_only_load'], g['hub_load'] = wrap(orig_cache), wrap(orig_hub)
    try:
        res = load_partition_ext(args)
    finally:
        g['cache_only_load'], g['hub_load'] = orig_cache, orig_hub
        dpp.load_dataset = inner
    tok = AutoTokenizer.from_pretrained('bert-base-uncased', do_lower_case=True, use_fast=True)

    def tf(ex):
        b = tok(ex['text'], padding='max_length', max_length=512, truncation=True)
        b['labels'] = [list(range(args.num_classes)).index(x) for x in ex['label']]
        return b
    val = held['val'].map(tf, batched=True)
    val.set_format('torch')
    return res, val, held['idx']


def load_partition_ext(args):
    """Same return shape as utils.data_pre_process.load_partition: (args, train, test, val, public, dict_users, fim).
    CIFAR-100 and LEDGAR go to the original function unchanged (STAGE_C_LOCAL, tests only, swaps its hub load)."""
    if args.dataset not in NEW_LOADERS:
        import utils.data_pre_process as dpp
        if _local_root() is None:
            # the original loader (unmodified) reads cifar100 / lex_glue through its own load_dataset name, which is
            # pointed at the cache-only load for the call (as STAGE_C_LOCAL does below for tests)
            orig = dpp.load_dataset
            dpp.load_dataset = cache_only_load
            try:
                return dpp.load_partition(args)
            finally:
                dpp.load_dataset = orig
        orig = dpp.load_dataset
        dpp.load_dataset = lambda name, *a, **k: hub_load(name, *a, **k)
        try:
            return dpp.load_partition(args)
        finally:
            dpp.load_dataset = orig
    if args.dataset == 'domainnet121':
        tr, te, fi, du = _domainnet(args)
    else:
        tr, te, fi, du = _instruction(args, args.dataset)
    return args, tr, te, None, None, du, fi


def collate_for(args, train=True):
    """The collate function of each dataset's loaders (ViT: the engines' vit_collate_fn / test_collate_fn; LEDGAR:
    args.data_collator as the original engine; instruction data: DataCollatorForSeq2Seq, as Alpaca-LoRA / Fed-pilot,
    on input_ids, attention_mask and labels only)."""
    from algorithms.engine.ffm_fedavg_depthffm_fim import test_collate_fn, vit_collate_fn
    k = task_kind(args)
    if k == 'image':
        return vit_collate_fn if train else test_collate_fn
    if k == 'text_cls':
        return args.data_collator
    from transformers import DataCollatorForSeq2Seq
    c = DataCollatorForSeq2Seq(tokenizer=args.tokenizer, padding=True, label_pad_token_id=-100, return_tensors='pt')

    def strip(features):
        return c([{kk: list(map(int, f[kk])) for kk in ('input_ids', 'attention_mask', 'labels')} for f in features])
    return strip
