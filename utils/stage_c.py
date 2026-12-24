"""Engine glue for the Stage C datasets (CP-10d 0030, docs/STAGE_C.md). The fedprism and fedhera engines call these
helpers only when args.dataset is not CIFAR-100; the CIFAR-100 path of both engines is unchanged, line for line."""
from torch.utils.data import DataLoader

from utils.datasets_ext import EXT_DATASETS, DatasetSplitExt, collate_for, load_partition_ext, task_kind


def is_ext(args):
    return args.dataset in EXT_DATASETS


def check(args, cfg):
    if args.dataset not in EXT_DATASETS + ('cifar100',):
        raise NotImplementedError(f'dataset {args.dataset!r} is not set up (docs/STAGE_C.md)')
    # CP-10d 0052: every dataset has a validation hold-out for development runs (step L and the LEDGAR / NI / Dolly
    # short-horizon lr rule, docs/SWEEP_D.md); Stage C / D configs keep prism_val_holdout 0 (stage_d tests)
    if is_ext(args) and args.method != 'fedhera' and args.dataset != 'domainnet121' and \
            int(cfg.get('prism_val_holdout', 0) or 0) > 0:
        raise NotImplementedError('prism_val_holdout on LEDGAR / NI / Dolly is implemented in the FedHera engine only '
                                  '(the short-horizon lr rule tunes FedHera-based arms): ' + str(args.dataset))


def load(args):
    return load_partition_ext(args)


def loaders(args, dataset_train, dict_users, dataset_fim):
    """Client loaders and the FIM loader, with the original engine's settings for each dataset (LEDGAR: FIM loader
    shuffled with args.data_collator, as ffm_fedavg_depthffm_fim)."""
    tr = collate_for(args, train=True)
    out = [DataLoader(DatasetSplitExt(dataset_train, dict_users[i], args), shuffle=True, collate_fn=tr,
                      batch_size=args.batch_size) for i in range(args.num_users)]
    fim = None
    if dataset_fim is not None:
        fim = DataLoader(dataset_fim, shuffle=(task_kind(args) == 'text_cls'), collate_fn=collate_for(args, train=False),
                         batch_size=args.batch_size)
    return out, fim


def model(args, cfg):
    from utils.model_ext import model_setup_ext
    return model_setup_ext(args, cfg.get('prism_lora_r'), cfg.get('prism_lora_alpha'))


def evaluate(net, dataset, args, t, stats=False):
    from utils.eval_ext import evaluate_task
    from utils.mem import release_amp_wrapper
    try:
        return evaluate_task(net, dataset, args, t, stats=stats)
    finally:   # CP-10d 0040: test.test_vit / test_ledgar (original) leave accelerate's AMP wrapper on the model
        release_amp_wrapper(net)


def fim(args, net, loader):
    from utils.fim_ext import fim_calculator
    return fim_calculator(args, net, loader)
