"""Stage C adapter for the ORIGINAL Fed-HeLLo engines (CP-10d 0030, docs/STAGE_C.md, "Original engine off CIFAR-100").

The original engine files are never modified. Off CIFAR-100 they cannot run as published:
  - LEDGAR: the original load_partition builds the data, but the original DatasetSplit returns
    `image, label = dataset[idx]` for every non-CIFAR dataset, which fails on a tokenized row (a dict of 4 tensors);
  - DomainNet-121: the original load_partition has no domainnet121 branch;
  - Natural Instructions / Dolly-15k: no loader, no causal-LM model in model_setup, no evaluation branch, and the FIM
    is defined for classifiers only. These cannot run on the original engines; this function refuses them.
For LEDGAR and DomainNet-121 the engine module's two names DatasetSplit (both) and load_partition (DomainNet-121
only) are rebound, for this process, to utils.datasets_ext.DatasetSplitExt / load_partition_ext. Nothing else in the
engine changes (allocation, client schedule, training, aggregation, evaluation, logging). The rebinding is recorded in
run_meta.json ('stage_c_adapter') and printed, so every such run is identifiable."""
import json
import os

ADAPTABLE = ('ledgar', 'domainnet121')
NOT_RUNNABLE = ('natural_instruction', 'dolly15k')
ENGINES = {'depthfl': 'algorithms.engine.ffm_fedavg_depthfl', 'depthffm': 'algorithms.engine.ffm_fedavg_depthffm',
           'depthffm_fim': 'algorithms.engine.ffm_fedavg_depthffm_fim'}


def adapt_original_engine(args):
    import importlib
    from utils.datasets_ext import DatasetSplitExt, load_partition_ext
    name = args.dataset
    if name in NOT_RUNNABLE:
        raise NotImplementedError(
            f'the original Fed-HeLLo engines cannot run {name}: the public code has no loader, no causal-LM model '
            'setup, no ROUGE-L evaluation and a classifier-only FIM for it (docs/STAGE_C.md). Use the fedprism engine '
            '(fedhello_fixed / straggler / exclusive configs) for this dataset.')
    if name not in ADAPTABLE:
        raise NotImplementedError(f'dataset {name!r} is not set up for the original engines')
    mod = importlib.import_module(ENGINES[args.model_heterogeneity])
    rebound = {'DatasetSplit': 'utils.datasets_ext.DatasetSplitExt'}
    mod.DatasetSplit = DatasetSplitExt
    if name == 'domainnet121' or os.environ.get('STAGE_C_LOCAL'):   # LEDGAR: tests only (offline local data)
        mod.load_partition = load_partition_ext
        rebound['load_partition'] = 'utils.datasets_ext.load_partition_ext'
    print(f'[STAGE_C] original engine {mod.__name__} on {name}: rebound {sorted(rebound)}', flush=True)
    meta = os.path.join(getattr(args, 'log_path', '') or '', 'run_meta.json')
    if os.path.isfile(meta) and args.accelerator.is_local_main_process:
        with open(meta) as f:
            m = json.load(f)
        m['stage_c_adapter'] = {'dataset': name, 'engine': mod.__name__, 'rebound': rebound}
        with open(meta, 'w') as f:
            json.dump(m, f, indent=1)
    return rebound
