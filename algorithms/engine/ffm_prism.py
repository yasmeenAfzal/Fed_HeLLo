"""FedPRISM engine (CP-8, fast track). Registered as `method: fedprism`.

It reuses the existing helpers unchanged (load_partition, model_setup, DatasetSplit, LocalUpdate,
FIMCalculator, test_vit) and replaces only:
  - allocation (§1.5 A-C) when prism_alloc = 'prism' or 'uniform'
  - aggregation (§1.3-§1.5 D-E) through prism_average_lora
With prism_alloc = 'fedhello', prism_agg = 'eq3', prism_kalman = False, weighting = 'uniform',
prism_schedule = 'global', server_momentum = 0 and every fix flag off, a round performs exactly the same
operations, in the same order and with the same global-RNG draws, as ffm_fedavg_depthffm_fim (the
equivalence test, tests/test_equivalence.py, checks this against the CP-1 golden).

Config keys (YAML; defaults in PRISM_DEFAULTS):
  prism_alloc      prism | fedhello | uniform | static (CP-10d 0032: fixed layers per tier, prism_static_layers,
                   for straggler / exclusive learning off the original engine)
  prism_agg        eq3 | hajek | ht | adaptive
  prism_kalman     bool
  weighting        uniform | samples
  prism_sigma      per_tier | pooled
  prism_eps, prism_beta, prism_beta_agg, prism_kmin, prism_trust, prism_q_rate, prism_kalman_coast
  prism_contributor_rule  uploaded | nonzero
  prism_schedule   global (np.random, as Fed-HeLLo) | private (FedPRISM generator from (seed, round));
                   'private' gives every arm of a comparison the same clients in every round
  server_momentum, server_lr   FedAvgM on the aggregated LoRA update (0 = off)
  fix_lr_decay, fix_freeze_match   bug-fix flags (§0.6), default off; same value for every arm
  prism_out        run directory for the JSONL logs (default: <log_path>/prism)
  server_step      scalar multiplying the aggregated LoRA update before it is applied (and before FedAvgM);
                   1.0 = current behaviour, available to every arm (CP-10d step-matched control)
  prism_eval_stats evaluate with utils/prism_eval.py: same accuracy as test_vit plus the number of distinct
                   predicted classes, predictive entropy and logit norm in eval.jsonl (default off)
  prism_eval_schedule  every (default: test and val every round) | sparse (val every round; test every
                   prism_eval_test_every rounds and in each of the last prism_eval_test_last rounds)
  prism_eval_isolate_rng  save the torch CPU/CUDA RNG state before evaluation and restore it after, so the
                   evaluation schedule cannot change training (default off: the equivalence path is unchanged)
  prism_stage2     none (default: current behaviour) | s1 (within-round shrinkage, needs prism_kalman false) |
                   s2 (correlation-gated Kalman stage, needs prism_kalman true; closed gate -> S1) |
                   s2b (as s2, but a closed gate applies the plain estimate, i.e. the no-Kalman update) |
                   s2j (as s2, but a closed gate applies positive-part James-Stein shrinkage of the estimate toward
                   the same round's Eq. 3 average, CP-10d 0020); CP-10d, see docs/PRISM.md
  prism_d_mode     none (default) | mime (FedPRISM-D: Mime-Lite-style local step along the server's last applied
                   per-layer update, norm-matched, weight prism_d_beta; download only) | scaffold (ablation: SCAFFOLD
                   with HT-weighted server control); utils/prism_d.py, CP-10d 0016
  prism_ess_guard  default false. true (S2c, needs prism_stage2 s2b): in the adaptive blend, a layer-round whose
                   Hajek weights have Kish ESS < 2 uses Eq. 3 (lambda = 0); CP-10d 0013, see docs/PRISM.md
  prism_drift      client-drift metrics against a rank-prism_drift_rank (64) all-layer LoRA oracle per client
                   (utils/drift.py, drift.jsonl); logging only, training unchanged; doubles local compute.
                   prism_drift_save_rounds: rounds whose per-epoch dW factors are saved (default none)
  aggregate_head   default false (the current regime: the classifier head is trained locally but never uploaded,
                   so the global head stays at its initialisation). true: every arm uploads the head and the server
                   applies a sample-weighted FedAvg of the head deltas (after server_step / FedAvgM, which act on
                   the LoRA update only). Not part of the CP-10d selection runs.
  prism_lora_r     default none (= rank 16 through the original model_setup). An integer: LoRA rank of the model
                   (utils/lora_rank.model_setup_rank; prism_lora_alpha default = the rank, i.e. alpha / r = 1 as at
                   r 16); the global RNG is left as model_setup leaves it, so runs stay paired with r 16. CP-10d 0028
  prism_save_lora  save the global LoRA tensors after each of the first N rounds to <run_dir>/lora_r<t>.pt (guard test)
  prism_val_holdout  number of CIFAR-100 training images held out as a validation set (0 = off). The set is
                   stratified (equal count per class), drawn from the ORIGINAL training indices with a fixed
                   generator (seed 0, purpose 'validation'), so it is the same for every arm and every seed. It is
                   removed before load_partition runs; val_acc is logged in eval.jsonl next to test_acc.
"""
import copy
import os
import re
import time
from fractions import Fraction

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.data_pre_process import load_partition, DatasetSplit
from utils.model_utils import model_setup
from utils.fim_calculator import FIMCalculator
from utils.prism_log import partition_sha256
from utils.prism import make_generator, allocate_client, successive_sampling_pi
from utils.prism_log import RunLogger
from utils.prism_eval import prism_eval
from test import test_vit
from utils.mem import on_copy, TRACK as MEM_TRACK, free_between_phases   # CP-10d 0042: per-phase memory

from ..solver.local_solver import LocalUpdate
from ..solver.global_aggregator import prism_average_lora, PrismServerState, PRISM_LAYER_RE
from .ffm_fedavg_depthffm_fim import vit_collate_fn, test_collate_fn, gpu_lock

PRISM_DEFAULTS = dict(
    prism_alloc='prism', prism_agg='adaptive', prism_kalman=True, weighting='uniform', prism_sigma='per_tier',
    prism_eps=0.05, prism_beta=0.9, prism_beta_agg=0.9, prism_kmin=0.2, prism_trust=2.0, prism_q_rate=0.05,
    prism_kalman_coast=False, prism_contributor_rule='uploaded', prism_schedule='global',
    server_momentum=0.0, server_lr=1.0, fix_lr_decay=False, fix_freeze_match=False, prism_out=None,
    prism_val_holdout=0, server_step=1.0, prism_eval_stats=False, prism_eval_schedule='every',
    prism_eval_test_every=5, prism_eval_test_last=10, prism_eval_isolate_rng=False, prism_save_lora=0,
    prism_stage2=None, prism_ess_guard=False, prism_d_mode='none', prism_d_beta=0.0, prism_drift=False, prism_drift_rank=64, prism_drift_save_rounds=None, aggregate_head=False,
    prism_lora_r=None, prism_lora_alpha=None, prism_static_layers=None,
)
_NOT_YET = ('fix_classifier_agg', 'fix_fim_samples', 'fix_kmeans_order', 'prism_prior', 'prism_client_scores')


VAL_HOLDOUT_SEED = 0   # fixed on purpose: the validation set must not change with the run seed


def holdout_indices(labels, n_holdout, n_classes):
    """Stratified, fixed hold-out: n_holdout / n_classes images of each class, chosen from the ORIGINAL training
    indices with make_generator(VAL_HOLDOUT_SEED, 0, 'validation'). Returns a sorted index array."""
    labels = np.asarray(labels)
    if n_holdout % n_classes:
        raise ValueError(f'prism_val_holdout ({n_holdout}) must be a multiple of the class count ({n_classes})')
    per = n_holdout // n_classes
    g = make_generator(VAL_HOLDOUT_SEED, 0, 'validation')
    out = []
    for c in range(n_classes):
        idx = np.flatnonzero(labels == c)
        if len(idx) < per:
            raise ValueError(f'class {c} has only {len(idx)} training images')
        out.append(np.sort(g.choice(idx, per, replace=False)))
    return np.sort(np.concatenate(out))


def _load_partition_with_holdout(args, n_holdout):
    """Run the unchanged load_partition on the training set minus a fixed validation hold-out.
    Only `utils.data_pre_process.load_dataset` is wrapped, for the duration of the call."""
    if args.dataset == 'domainnet121':   # CP-10d 0052 (step L): the hold-out inside the DomainNet-121 loader
        from utils.datasets_ext import _domainnet
        tr, te, fi, du, (val, idx) = _domainnet(args, n_holdout)
        return (args, tr, te, None, None, du, fi), val, idx
    if args.dataset in ('natural_instruction', 'dolly15k'):   # CP-10d 0052: LLM short-horizon lr rule
        from utils.datasets_ext import _instruction
        tr, te, fi, du, (val, idx) = _instruction(args, args.dataset, n_holdout)
        return (args, tr, te, None, None, du, fi), val, idx
    if args.dataset == 'ledgar':
        from utils.datasets_ext import ledgar_with_holdout
        return ledgar_with_holdout(args, n_holdout)
    if args.dataset != 'cifar100' or 'vit' not in args.model:
        raise NotImplementedError('prism_val_holdout is implemented for CIFAR-100, DomainNet-121, LEDGAR, '
                                  'Natural Instructions and Dolly-15k only')
    import utils.data_pre_process as dpp
    from transformers import AutoImageProcessor
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor
    orig = dpp.load_dataset
    held = {}

    def load_dataset(name, *a, **k):
        ds = orig(name, *a, **k)
        if name == 'cifar100' and 'val' not in held:
            idx = holdout_indices(ds['train']['fine_label'], n_holdout, 100)
            keep = np.setdiff1d(np.arange(len(ds['train'])), idx)
            held['val'] = ds['train'].select(idx.tolist())
            held['idx'] = idx
            ds['train'] = ds['train'].select(keep.tolist())
        return ds

    dpp.load_dataset = load_dataset
    try:
        res = load_partition(args)
    finally:
        dpp.load_dataset = orig
    proc = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')   # as load_partition
    tf = Compose([Resize(proc.size['height']), ToTensor(), Normalize(mean=proc.image_mean, std=proc.image_std)])

    def preprocess_val(batch):
        batch['pixel_values'] = [tf(im.convert('RGB')) for im in batch['img']]
        return batch

    return res, held['val'].with_transform(preprocess_val), held['idx']


def _args_dict(args):
    """Plain dict of the run arguments (args is an mmengine Config, so vars() does not list its keys)."""
    src = dict(args.items()) if hasattr(args, 'items') else vars(args)
    return {k: v for k, v in src.items() if isinstance(v, (int, float, str, bool, list, type(None)))}


def _cfg(args):
    c = {k: getattr(args, k, v) for k, v in PRISM_DEFAULTS.items()}
    for k in _NOT_YET:
        if getattr(args, k, False):
            raise NotImplementedError(f'{k} is not implemented in the fast-track engine')
    if c['prism_alloc'] not in ('prism', 'fedhello', 'uniform', 'static'):
        raise ValueError(c['prism_alloc'])
    if (c['prism_alloc'] == 'static') != (c['prism_static_layers'] is not None):
        raise ValueError('prism_alloc static needs prism_static_layers (one layer list per tier), and only it does')
    if c['prism_eval_schedule'] not in ('every', 'sparse'):
        raise ValueError(c['prism_eval_schedule'])
    if c['prism_schedule'] not in ('global', 'private'):
        raise ValueError(c['prism_schedule'])
    if c['prism_stage2'] in ('none', 'None', ''):
        c['prism_stage2'] = None
    if c['prism_stage2'] not in (None, 's1', 's2', 's2b', 's2j'):
        raise ValueError(f"prism_stage2 must be none, s1, s2, s2b or s2j, got {c['prism_stage2']}")
    if c['prism_stage2'] == 's1' and c['prism_kalman']:
        raise ValueError('prism_stage2 s1 replaces the Kalman stage: set prism_kalman false')
    if c['prism_stage2'] in ('s2', 's2b', 's2j') and not c['prism_kalman']:
        raise ValueError(f"prism_stage2 {c['prism_stage2']} gates the Kalman stage: set prism_kalman true")
    if c['prism_ess_guard'] and (c['prism_stage2'] != 's2b' or c['prism_agg'] != 'adaptive'):
        raise ValueError('prism_ess_guard (S2c) needs prism_stage2 s2b and prism_agg adaptive')
    if c['prism_d_mode'] not in ('none', 'mime', 'scaffold'):
        raise ValueError(f"prism_d_mode must be none, mime or scaffold, got {c['prism_d_mode']}")
    if c['prism_d_mode'] != 'none' and not c['fix_freeze_match']:
        raise ValueError('prism_d_mode needs fix_freeze_match true (the gradient hook lives in LocalUpdateExactFreeze)')
    if c['prism_d_mode'] == 'mime' and not 0.0 <= float(c['prism_d_beta']) <= 1.0:
        raise ValueError('prism_d_beta must be in [0, 1]')
    if c['prism_drift'] and not c['fix_freeze_match']:
        raise ValueError('prism_drift needs fix_freeze_match true (the per-epoch hook lives in LocalUpdateExactFreeze)')
    return c


def _mean_of(diag, key):
    v = [d[key] for d in diag.values() if d.get(key) is not None]
    return float(np.mean(v)) if v else None


def _frac_true(diag, key):
    v = [bool(d[key]) for d in diag.values() if d.get(key) is not None]
    return float(np.mean(v)) if v else None


def exact_frozen(name, excluded):
    """True when parameter `name` sits in a transformer layer whose index is in `excluded` (exact match)."""
    m = PRISM_LAYER_RE.search(name)
    return m is not None and int(m.group(1)) in excluded


def substring_frozen(name, no_weight_lora):
    """The original LocalUpdate.lora_tuning rule (CP-0 4.7), kept for the comparison test."""
    return any(str(nd) in name for nd in no_weight_lora)


def train_micro_of(args):
    """CP-10d 0052: the train_micro_batch config value (0 / None = off); refused unless the task is text
    classification (row-mean loss: the chunked gradient is the full-batch gradient only for that)."""
    try:   # some callers pass a mapping whose missing attributes raise KeyError
        m = int(getattr(args, 'train_micro_batch', 0) or 0)
    except KeyError:
        m = 0
    if m < 0:
        raise ValueError('train_micro_batch must be >= 0')
    if m and (getattr(args, 'data_type', None) != 'text' or getattr(args, 'dataset', None) != 'ledgar'):
        raise ValueError('train_micro_batch is for LEDGAR (sequence classification, row-mean loss) only')
    return m


class LocalUpdateExactFreeze(LocalUpdate):
    """`--fix_freeze_match` (CP-0 4.7): identical to LocalUpdate.lora_tuning except that a parameter goes to
    the lr = 0 group when its EXACT layer index (`.layer.<j>.`) is excluded, instead of any substring match.
    Used only when the flag is on; LocalUpdate itself is not changed.
    epoch_hook (CP-10d 0008, drift metrics): if set, called as epoch_hook(model, epoch) after each local epoch;
    it only reads the weights.
    grad_hook (CP-10d 0016, FedPRISM-D / SCAFFOLD): if set, called as grad_hook(model, accelerator) after each
    backward and before optimizer.step(); it edits the gradients of the trained LoRA layers. None (default): the
    loop is unchanged.
    train_micro_batch (CP-10d 0052, config key, default 0 = off): each batch's forward / backward runs in chunks of at
    most that many rows with full-batch dropout masks (utils/micro_batch.py); one optimizer step per batch as before.
    Text classification (LEDGAR) only.
    epoch_begin_hook (CP-10d 0052, Fisher factors of utils/fisher.py): if set, called as epoch_begin_hook(model, epoch)
    before each local epoch; it only installs bookkeeping. None (default): the loop is unchanged."""
    epoch_hook = None
    grad_hook = None
    epoch_begin_hook = None

    def lora_tuning(self, model, ldr_train, args, client_index, client_real_id, round, hete_group_id):
        import numpy as _np
        from accelerate import Accelerator, DistributedDataParallelKwargs
        from tqdm import tqdm
        accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
        if isinstance(getattr(args, 'heterogeneous_group' + str(hete_group_id) + '_lora'), list):
            no_weight_lora = list(set(range(args.lora_layer)) - set(getattr(args, 'heterogeneous_group' + str(hete_group_id) + '_lora')))
        else:
            no_weight_lora = list(set(range(args.lora_layer)) - set(args.block_ids_list[client_real_id]))
        if len(no_weight_lora) == args.lora_layer:
            return model.state_dict(), None, no_weight_lora
        excluded = set(int(x) for x in no_weight_lora)

        def frozen(n):
            return exact_frozen(n, excluded)

        optimizer = torch.optim.AdamW([
            {'params': [p for n, p in model.named_parameters() if not frozen(n)]},
            {'params': [p for n, p in model.named_parameters() if frozen(n)], 'lr': 0.0},
        ], lr=args.local_lr)
        model, optimizer, train_dataloader = accelerator.prepare(model, optimizer, ldr_train)
        micro = train_micro_of(args)
        if micro:
            from utils.micro_batch import micro_backward
        total_loss = []
        for t_au in range(self.args.tau):
            if self.epoch_begin_hook is not None:
                self.epoch_begin_hook(accelerator.unwrap_model(model), t_au)
            with accelerator.accumulate(model):
                for step, batch in tqdm(enumerate(train_dataloader), total=len(train_dataloader),
                                        desc=f'Local Training Client {client_index} Tau: {t_au}',
                                        disable=(not accelerator.is_local_main_process)):
                    optimizer.zero_grad()
                    if micro:   # CP-10d 0052 (docs/STAGE_D.md amendment 2026-12-24b): same update, chunks of rows
                        loss = micro_backward(model, batch, micro, accelerator.backward)
                    else:
                        loss = model(**batch).loss
                        accelerator.backward(loss)
                    if self.grad_hook is not None:
                        self.grad_hook(model, accelerator)
                    optimizer.step()
                    if accelerator.is_local_main_process:
                        total_loss.append(loss.detach().float().cpu())
                    accelerator.wait_for_everyone()
            if self.epoch_hook is not None:
                self.epoch_hook(accelerator.unwrap_model(model), t_au)
        args.logger.info(f'Total local training loss is: {_np.mean(total_loss)}', main_process_only=True)
        sd = accelerator.unwrap_model(model).state_dict()
        from utils.mem import release_accelerator, release_amp_wrapper   # CP-10d 0040: AMP-wrapper cycle (class E)
        release_amp_wrapper(model)
        release_accelerator(accelerator)
        return sd, _np.mean(total_loss), no_weight_lora


def ffm_prism(args):
    cfg = _cfg(args)
    from utils import stage_c
    ext = stage_c.is_ext(args)   # CP-10d 0030: LEDGAR / DomainNet-121 / instruction data; CIFAR-100 path unchanged
    stage_c.check(args, cfg)
    if 'vit' not in args.model and not ext:
        raise NotImplementedError('the fast-track FedPRISM engine supports the ViT path only')
    if not isinstance(getattr(args, 'heterogeneous_group0_lora'), int):
        raise NotImplementedError('the FedPRISM engine needs integer layer budgets (heterogeneous_group*_lora)')

    # ------------------------------------------------------------------ setup: as ffm_fedavg_depthffm_fim
    tl = {'engine_start': time.time()}   # absolute timestamps (epoch seconds) for timeline.jsonl
    n_hold = int(cfg['prism_val_holdout'])
    holdout_set, holdout_idx = None, None
    if n_hold > 0:
        parts, holdout_set, holdout_idx = _load_partition_with_holdout(args, n_hold)
    elif ext:
        parts = stage_c.load(args)
    else:
        parts = load_partition(args)
    args, dataset_train, dataset_test, dataset_val, dataset_public, dict_users, dataset_fim = parts
    tl['data_ready'] = time.time()
    args.logger.info('num. of users:{}'.format(len(dict_users)), main_process_only=True)
    if ext:
        args, net_glob, global_model, args.dim = stage_c.model(args, cfg)
    elif cfg['prism_lora_r'] is None:
        args, net_glob, global_model, args.dim = model_setup(args)
    else:   # CP-10d 0028 (B1b): LoRA rank option; RNG left as model_setup leaves it (utils/lora_rank.py)
        from utils.lora_rank import model_setup_rank
        args, net_glob, global_model, args.dim = model_setup_rank(
            args, int(cfg['prism_lora_r']),
            cfg['prism_lora_alpha'] if cfg['prism_lora_alpha'] is not None else int(cfg['prism_lora_r']))
    args.logger.info('model dim: ' + str(args.dim), main_process_only=True)
    tl['model_ready'] = time.time()
    data_loader_list = []
    if ext:
        data_loader_list, dataset_fim = stage_c.loaders(args, dataset_train, dict_users, dataset_fim)
    else:
        for i in range(args.num_users):
            dataset = DatasetSplit(dataset_train, dict_users[i], args)
            data_loader_list.append(DataLoader(dataset, shuffle=True, collate_fn=vit_collate_fn, batch_size=args.batch_size))
        dataset_fim = DataLoader(dataset_fim, collate_fn=test_collate_fn, batch_size=args.batch_size)

    group_num = len(args.heterogeneous_group)
    group_cnt = []
    for g in range(group_num):
        if g == group_num - 1:
            group_cnt.append(args.num_users - sum(group_cnt))
        else:
            group_cnt.append(int(args.num_users * float(Fraction(args.heterogeneous_group[g]))))
    args.user_groupid_list = []
    for gid, c in enumerate(group_cnt):
        args.user_groupid_list += [gid] * c
    l = args.lora_layer
    budgets = [getattr(args, 'heterogeneous_group' + str(g) + '_lora') for g in args.user_groupid_list]
    if cfg['prism_alloc'] == 'static':
        if len(cfg['prism_static_layers']) != group_num or any(
                len(cfg['prism_static_layers'][g]) != getattr(args, f'heterogeneous_group{g}_lora') for g in range(group_num)):
            raise ValueError('prism_static_layers must list heterogeneous_group<g>_lora layers for every tier g')
    n_true = [len(dict_users[i]) for i in range(args.num_users)]

    state = PrismServerState(global_model, mode=cfg['prism_agg'], kalman=bool(cfg['prism_kalman']),
                             weighting=cfg['weighting'], beta=cfg['prism_beta'], beta_agg=cfg['prism_beta_agg'],
                             kmin=cfg['prism_kmin'], trust=cfg['prism_trust'], rho=cfg['prism_q_rate'],
                             sigma_mode=cfg['prism_sigma'], coast=bool(cfg['prism_kalman_coast']),
                             contributor_rule=cfg['prism_contributor_rule'], stage2=cfg['prism_stage2'],
                             ess_guard=bool(cfg['prism_ess_guard']))
    if len(state.layers) != l:
        raise ValueError(f'model has {len(state.layers)} LoRA layers, config lora_layer = {l}')
    solver_cls = LocalUpdateExactFreeze if cfg['fix_freeze_match'] else LocalUpdate
    momentum_buf = {}
    from utils.prism_d import ClientCorrection
    corr = ClientCorrection(cfg['prism_d_mode'], float(cfg['prism_d_beta']), args.num_users)
    pseed = int(getattr(args, 'prism_seed', args.seed))   # seed + repeat index, set in main.py
    rep = int(getattr(args, 'prism_repeat', 0))
    run_dir = cfg['prism_out'] or os.path.join(args.log_path, 'prism')
    if os.environ.get('FEDPRISM_RUN_TAG'):   # set by the CP-10 sbatch: two tasks with the same config may start in
        run_dir = f"{run_dir}_{os.environ['FEDPRISM_RUN_TAG']}"   # the same second and share log_path
    if rep:
        run_dir = f'{run_dir}_rep{rep}'   # repeats share log_path; keep their JSONL files apart
    log = RunLogger(run_dir, enabled=args.accelerator.is_local_main_process)
    print(f'[PRISM] run_dir {os.path.abspath(run_dir)}', flush=True)   # read by the CP-10 sbatch
    link = os.environ.get('FEDPRISM_LINK')   # CP-10 sbatch: link the run dir now, so a run that is killed later
    if link and args.accelerator.is_local_main_process:   # (time limit, OOM) is still found by the analysis
        os.makedirs(os.path.dirname(os.path.abspath(link)), exist_ok=True)
        if os.path.islink(link):
            os.remove(link)
        os.symlink(os.path.abspath(run_dir), link)
    log.manifest(_args_dict(args),
                 {'prism': cfg, 'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'),
                  'slurm_array': os.environ.get('SLURM_ARRAY_JOB_ID'), 'slurm_task': os.environ.get('SLURM_ARRAY_TASK_ID'),
                  'n_i': n_true, 'tier': args.user_groupid_list, 'c_i': budgets,
                  'partition_sha256': partition_sha256(dict_users),   # V6, logging only
                  'val_holdout': None if holdout_idx is None else
                  {'n': int(len(holdout_idx)), 'seed': VAL_HOLDOUT_SEED,
                   'sha256_indices': __import__('hashlib').sha256(np.asarray(holdout_idx, np.int64).tobytes()).hexdigest()}})
    drift = None
    if cfg['prism_drift']:   # CP-10d 0008 A: logging only (training unchanged, tested)
        from utils.drift import DriftTracker
        drift = DriftTracker(net_glob, rank=cfg['prism_drift_rank'], save_rounds=cfg['prism_drift_save_rounds'],
                             run_dir=run_dir if args.accelerator.is_local_main_process else None)
    pi_cache = {}
    for k, v in tl.items():
        log.append('timeline.jsonl', {'event': k, 't': v})
    best_test_acc = 0.0
    metric_keys = {'Accuracy': 0, 'F1': 0, 'Macro_F1': 0, 'Micro_F1': 0}
    pi_all = np.zeros((args.num_users, l))

    for t in range(args.round):
        times = {}
        t0 = time.time()
        log.append('timeline.jsonl', {'event': 'round_start', 'round': t, 't': t0})
        # -------------------------------------------------------------- allocation, part 1 (before selection)
        q = None
        if cfg['prism_alloc'] == 'fedhello':
            # verbatim logic of ffm_fedavg_depthffm_fim (bone prior, FIM every fim_every_iter rounds)
            if t > args.fim_prior_epoch - 1 and t % args.fim_every_iter == 0:
                # Paired arms (prism_schedule=private): the FIM pass draws from the torch RNG (DataLoader base
                # seed), which only the Fed-HeLLo-allocation arms run. Restore the torch state afterwards so all
                # arms keep the same torch stream (minibatch order, dropout). The global/equivalence path is
                # left exactly as the original engine.
                keep_torch = cfg['prism_schedule'] == 'private'
                if keep_torch:
                    cpu_state = torch.get_rng_state()
                    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                gpu_lock.acquire()
                calc = (stage_c.fim(args, copy.deepcopy(net_glob), dataset_fim) if ext
                        else FIMCalculator(args, copy.deepcopy(net_glob), dataset_fim))
                fim = calc.compute_fim(empirical=True, verbose=True, every_n=None)
                log.append('timeline.jsonl', {'event': 'fim_done', 'round': t, 't': time.time()})
                gpu_lock.release()
                if keep_torch:
                    torch.set_rng_state(cpu_state)
                    if cuda_state is not None:
                        torch.cuda.set_rng_state_all(cuda_state)
                layers_rank, cluster_labels = calc.bottom_k_layers(fim, k=args.lora_layer)
                observed_probability = []
                for label in cluster_labels:
                    if label == 0:
                        observed_probability.append('1/27')
                    elif label == 1:
                        observed_probability.append('2/27')
                    elif label == 2:
                        observed_probability.append('1/9')
                observed_probability = np.array([float(Fraction(x)) for x in observed_probability])
                observed_probability /= sum(observed_probability)
                args.block_ids_list = []
                for gid in args.user_groupid_list:
                    layer_list = np.random.choice(range(args.lora_layer), p=observed_probability,
                                                  size=getattr(args, 'heterogeneous_group' + str(gid) + '_lora'),
                                                  replace=False)
                    args.block_ids_list.append(sorted(layer_list))
                q = observed_probability
            else:
                args.block_ids_list = []
                for gid in args.user_groupid_list:
                    layer_list = np.random.choice(range(args.lora_layer),
                                                  p=[float(Fraction(x)) for x in args.layer_prob],
                                                  size=getattr(args, 'heterogeneous_group' + str(gid) + '_lora'),
                                                  replace=False)
                    args.block_ids_list.append(sorted(layer_list))
                q = np.array([float(Fraction(x)) for x in args.layer_prob])
            for i in range(args.num_users):              # exact pi of numpy successive sampling (no RNG)
                key = (tuple(np.round(q, 15)), budgets[i])
                if key not in pi_cache:
                    pi_cache[key] = successive_sampling_pi(q / q.sum(), budgets[i])
                pi_all[i] = pi_cache[key]
        times['alloc_pre'] = time.time() - t0

        args.logger.info('Round: ' + str(t) + '/' + str(args.round), main_process_only=True)
        if cfg['fix_lr_decay']:
            if (t + 1) % args.lr_step_size == 0:
                args.local_lr = args.local_lr * args.decay_weight
        else:
            if t+1 % args.lr_step_size == 0:   # noqa: E228  (CP-0 4.1, kept verbatim when the fix is off)
                args.local_lr = args.local_lr * args.decay_weight

        # -------------------------------------------------------------- client selection
        if cfg['prism_schedule'] == 'global':
            selected_idxs = list(np.random.choice(range(args.num_users), args.num_selected_users, replace=False))
        else:
            sg = make_generator(pseed, t, 'schedule')
            selected_idxs = list(sg.choice(args.num_users, args.num_selected_users, replace=False))
        print('selected client idxs: ' + str(selected_idxs))

        # -------------------------------------------------------------- allocation, part 2 (PRISM / uniform)
        t1 = time.time()
        if cfg['prism_alloc'] == 'static':   # straggler / exclusive: the same layers for a tier in every round
            args.block_ids_list = [sorted(int(x) for x in cfg['prism_static_layers'][g]) for g in args.user_groupid_list]
            for i in selected_idxs:
                pi_all[i] = 0.0
                pi_all[i][args.block_ids_list[i]] = 1.0
        elif cfg['prism_alloc'] != 'fedhello':
            if not hasattr(args, 'block_ids_list') or len(getattr(args, 'block_ids_list', [])) != args.num_users:
                args.block_ids_list = [list(range(l)) for _ in range(args.num_users)]
            gen = make_generator(pseed, t, 'allocation')
            scores = state.scores.scores() if cfg['prism_alloc'] == 'prism' else np.ones(l)
            for i in selected_idxs:
                pi_i, sel = allocate_client(scores, budgets[i], cfg['prism_eps'], gen)
                pi_all[i] = pi_i
                args.block_ids_list[i] = sorted(int(x) for x in sel)
        times['alloc'] = times['alloc_pre'] + time.time() - t1

        # -------------------------------------------------------------- local training (as the existing engine)
        MEM_TRACK.start_round()
        MEM_TRACK.begin('train')
        t2 = time.time()
        net_glob.train()
        local_solver = solver_cls(args=args)
        local_losses, local_updates, delta_norms, metas, loss_tier = [], [], [], [], {}
        head_updates = []
        ctrl_deltas, ctrl_pis, corr.bytes_down = [], [], 0
        if drift is not None:
            drift.begin_round(global_model)
        for num_index, i in enumerate(selected_idxs):
            if drift is not None:
                rng_start, c_ep, o_ep = drift.rng_get(), [], []
                local_solver.epoch_hook = drift.client_hook(c_ep)
            if corr.mode != 'none':   # FedPRISM-D / SCAFFOLD: gradient edit for the layers this client trains
                local_solver.grad_hook = corr.grad_hook(i, set(int(x) for x in args.block_ids_list[i]))
            local_model, local_loss, no_weight_lora = local_solver.lora_tuning(
                model=copy.deepcopy(net_glob), ldr_train=data_loader_list[i], args=args, client_index=num_index,
                client_real_id=i, round=t, hete_group_id=args.user_groupid_list[i])
            if drift is not None:
                local_solver.epoch_hook = None
                drift.train_oracle(net_glob, data_loader_list[i], args, rng_start, o_ep)
                drift.add_client(i, args.user_groupid_list[i], set(range(l)) - set(int(x) for x in no_weight_lora),
                                 n_true[i] if cfg['weighting'] == 'samples' else 1.0, c_ep, o_ep)
            if cfg['aggregate_head']:   # section 4: head trained locally, uploaded, sample-weighted FedAvg
                head_updates.append((n_true[i], {k: local_model[k].detach().cpu() - global_model[k].detach().cpu()
                                                 for k in global_model if 'classifier' in k and 'modules_to_save' in k}))
            if local_loss:
                local_losses.append(local_loss)
                loss_tier.setdefault(str(args.user_groupid_list[i]), []).append(float(local_loss))
            model_update = {}
            for k in global_model.keys():
                if 'lora' in k:
                    if int(re.findall(r"\d+", k)[0]) not in no_weight_lora:
                        model_update[k] = local_model[k].detach().cpu() - global_model[k].detach().cpu()
            local_solver.grad_hook = None
            if corr.mode == 'scaffold' and model_update:
                ctrl_deltas.append(corr.scaffold_client_end(i, model_update, args.tau * len(data_loader_list[i]),
                                                            args.local_lr))
                ctrl_pis.append({j: float(pi_all[i][j]) for j in range(l)})
            if model_update:
                delta_norms.append(torch.norm(torch.cat([torch.flatten(v) for v in model_update.values()])))
            local_updates.append(model_update)
            metas.append({'n': n_true[i], 'pi': pi_all[i].copy(), 'tier': args.user_groupid_list[i],
                          'lr': args.local_lr, 'steps': args.tau * len(data_loader_list[i])})
            del local_model
            MEM_TRACK.client()
        times['train'] = time.time() - t2
        MEM_TRACK.end('train')
        if len(local_updates) == 0:
            continue
        norm = float(torch.median(torch.stack(delta_norms))) if delta_norms else float('nan')
        train_loss = float(sum(local_losses) / len(local_losses)) if local_losses else float('nan')

        # -------------------------------------------------------------- aggregation (+ optional FedAvgM)
        head_before = {k: global_model[k].detach().cpu().clone() for k in global_model if 'classifier' in k}  # diag
        t3 = time.time()
        mom = float(cfg['server_momentum'])
        sstep = float(cfg['server_step'])
        d_before = ({k: global_model[k].detach().cpu().clone() for k in global_model if 'lora' in k}
                    if corr.mode == 'mime' else None)
        if mom > 0 or sstep != 1.0:
            before = {k: global_model[k].detach().cpu().clone() for k in global_model if 'lora' in k or 'classifier' in k}
        global_model, diag = prism_average_lora(args, global_model, local_updates, metas, state, round_=t)
        if sstep != 1.0:   # step-matched control: theta = old + server_step * (aggregate - old)
            for k, old in before.items():
                global_model[k] = old + sstep * (global_model[k].detach().cpu() - old)
        if mom > 0:
            for k, old in before.items():
                step = global_model[k].detach().cpu() - old
                momentum_buf[k] = mom * momentum_buf[k] + step if k in momentum_buf else step
                global_model[k] = old + float(cfg['server_lr']) * momentum_buf[k]
        if head_updates:   # after server_step / FedAvgM, which act on the LoRA update only when the head is aggregated
            ntot = float(sum(n for n, _ in head_updates))
            for k in head_updates[0][1]:
                global_model[k] = global_model[k].detach().cpu() + sum((n / ntot) * u[k] for n, u in head_updates)
        d_norms = corr.end_round(d_before, {k: global_model[k] for k in d_before}) if d_before is not None else {}
        if ctrl_deltas:
            corr.scaffold_server(ctrl_deltas, ctrl_pis)
        times['aggregate'] = time.time() - t3
        drift_row = drift.end_round(t, global_model) if drift is not None else None
        head_change = float(torch.sqrt(sum(((global_model[k].detach().cpu().double() - v.double()) ** 2).sum()
                                           for k, v in head_before.items()))) if head_before else None

        # -------------------------------------------------------------- evaluation (as the existing engine)
        free_between_phases()
        MEM_TRACK.begin('eval')
        t4 = time.time()
        net_glob.load_state_dict(global_model)
        net_glob.eval()
        test_stats = val_stats = None
        if cfg['prism_eval_isolate_rng']:   # evaluation must not move the training RNG streams
            rng_cpu = torch.get_rng_state()
            rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        do_test = (cfg['prism_eval_schedule'] == 'every' or (t + 1) % int(cfg['prism_eval_test_every']) == 0
                   or t >= args.round - int(cfg['prism_eval_test_last']))
        test_acc = None
        test_extra = None
        if do_test and ext:   # primary metric of the dataset (accuracy / macro-F1 / ROUGE-L), logged as test_acc
            test_acc, test_extra = stage_c.evaluate(copy.deepcopy(net_glob), dataset_test, args, t,
                                                    stats=bool(cfg['prism_eval_stats']))
        elif do_test and cfg['prism_eval_stats']:
            test_acc, test_stats = prism_eval(copy.deepcopy(net_glob), dataset_test, args, t)
        elif do_test:
            test_acc, _ = on_copy(test_vit, net_glob, dataset_test, args, t)
        t_test = time.time() - t4
        val_acc = None
        if holdout_set is not None:   # same model, same round
            if cfg['prism_eval_stats']:
                val_acc, val_stats = prism_eval(copy.deepcopy(net_glob), holdout_set, args, t)
            else:
                val_acc, _ = on_copy(test_vit, net_glob, holdout_set, args, t)
        if cfg['prism_eval_isolate_rng']:
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state_all(rng_cuda)
        if test_acc is not None and test_acc > best_test_acc:
            best_test_acc = test_acc
            metric_keys['Accuracy'] = 1
        times['eval'] = time.time() - t4
        MEM_TRACK.end('eval')
        times['eval_test'], times['eval_val'] = t_test, times['eval'] - t_test
        times['round'] = time.time() - t0
        args.logger.info('t {:3d}: train_loss = {:.3f}, norm = {:.3f}, test_acc = {}'.format(
            t, train_loss, norm, 'skipped' if test_acc is None else f'{test_acc:.3f}'), main_process_only=True)
        if int(cfg['prism_save_lora']) > t and args.accelerator.is_local_main_process:
            torch.save({k: v.detach().cpu().clone() for k, v in global_model.items() if 'lora' in k},
                       os.path.join(run_dir, f'lora_r{t}.pt'))

        # -------------------------------------------------------------- logging (no RNG)
        lams = [d['lam'] for d in diag.values() if d.get('C', 0) >= 1 and d.get('lam') == d.get('lam')]
        Ks = [d['K'] for d in diag.values() if 'K' in d]
        stat = [d for d in diag.values() if d.get('C', 0) >= 2]
        bytes_up = sum(v.numel() * v.element_size() for u in local_updates for v in u.values())
        bytes_up += sum(v.numel() * v.element_size() for _, u in head_updates for v in u.values())
        bytes_up += sum(v.numel() * 4 for d in ctrl_deltas for v in d.values())   # SCAFFOLD control deltas
        log.append('rounds.jsonl', {
            'mem': MEM_TRACK.take(),
            'round': t, 'selected': [int(i) for i in selected_idxs], 'lr': args.local_lr,
            'train_loss': train_loss, 'train_loss_tier': {k: float(np.mean(v)) for k, v in loss_tier.items()},
            'median_update_norm': norm, 'bytes_up': bytes_up,
            'layers_zero_contrib': int(sum(1 for d in diag.values() if d.get('C', 0) == 0)),
            'mean_lambda': float(np.mean(lams)) if lams else None, 'mean_K': float(np.mean(Ks)) if Ks else None,
            'frac_clipped': float(np.mean([bool(d.get('clip', False)) for d in diag.values()])),
            'frac_sigma_fallback': float(np.mean([d['sigma_fallback'] for d in stat])) if stat else None,
            'frac_per_tier_not_updated': float(np.mean([not d['sigma_per_tier_updated'] for d in stat])) if stat else None,
            'agg_mode': cfg['prism_agg'], 'kalman': bool(cfg['prism_kalman']), 'alloc': cfg['prism_alloc'],
            'stage2': cfg['prism_stage2'], 'aggregate_head': bool(cfg['aggregate_head']),
            'global_drift': None if drift_row is None else drift_row['global_drift'],
            'mean_rel_drift_all': None if drift_row is None else drift_row['mean_rel_drift_all'],
            'mean_s1_factor': _mean_of(diag, 's1_factor'),
            'frac_s2_gate_open': _frac_true(diag, 's2_gate'),
            'mean_s2j_factor': _mean_of(diag, 's2j_factor'),
            'head_change_norm': head_change,
            'prism_d': None if corr.mode == 'none' else {
                'mode': corr.mode, 'beta': corr.beta, 'bytes_down_extra': corr.bytes_down,
                'server_dir_layers': len(corr.u), 'mean_applied_layer_norm': float(np.mean(list(d_norms.values())))
                if d_norms else None, 'control_keys': len(corr.c),
                # cos(u_{t-1,l}, applied_{t,l}) per layer: how well last round's direction (used by the clients this
                # round) matches the update applied this round (staleness of the correction; mime only)
                'cos_prev_dir': {str(j): c for j, c in sorted(corr.last_cos.items())},
                'mean_cos_prev_dir': float(np.mean(list(corr.last_cos.values()))) if corr.last_cos else None},   # server-side change of the classifier head (not uploaded, not filtered)
            'times_s': times, 'overhead_frac': (times['alloc'] + times['aggregate']) / max(times['round'], 1e-9),
        })
        sc = state.scores.scores()
        for j in state.layers:
            d = diag[j]
            stj = state.states[j]
            log.append('layers.jsonl', {
                'round': t, 'layer': j, 'unit_type': 'layer', 'unit_id': j, 's_j': float(sc[j]), 'n_j': state.scores.n[j],
                'mean_pi': float(np.mean(pi_all[selected_idxs, j])), 'C': d.get('C', 0),
                'contributors': d.get('contributors', []), 'zero_delta_contributors': d.get('zero_delta_contributors', 0),
                'lambda': d.get('lam'), 'K': d.get('K'), 'R': d.get('R'), 'P': d.get('P'), 'Q': d.get('Q'),
                'clip': d.get('clip'), 'A_norm': d.get('A_norm'), 'applied_norm': d.get('applied_norm'),
                'x_norm': d.get('x_norm'), 'x_prev_norm': d.get('x_prev_norm'), 'innov_norm': d.get('innov_norm'),
                'P_pred': d.get('P_pred'), 'Q_raw': d.get('Q_raw'), 'factors': d.get('factors'),
                'filtered_keys': 'lora_A+lora_B of query,value in this layer (one filter, shared K)', 'sigma2_pooled': stj.sigma2,
                'sigma2_per_tier': stj.sigma2_tier, 'b_hat': stj.b, 'sigma_fallback': d.get('sigma_fallback'),
                'sigma_per_tier_updated': d.get('sigma_per_tier_updated'),
                's1_factor': d.get('s1_factor'), 's1_var': d.get('s1_var'), 's2_gate': d.get('s2_gate'),
                's2_t': d.get('s2_t'), 's2_n': d.get('s2_n'), 's2_applied': d.get('s2_applied'),
                's2j_factor': d.get('s2j_factor'), 's2j_var': d.get('s2j_var'),
                # CP-10d 0013, logging only: blend weights of A (Kish ESS of the final / Hajek / Eq. 3 weights,
                # largest final weight), lambda_star's relative guard, and the S2c ESS guard
                'w_max': d.get('w_max'), 'ess_f': d.get('ess_f'), 'ess_h': d.get('ess_h'), 'ess_3': d.get('ess_3'),
                'lam_guard': d.get('lam_guard'), 'ess_guard': d.get('ess_guard', False),
            })
        if drift_row is not None:
            log.append('drift.jsonl', drift_row)
        log.append('timeline.jsonl', {'event': 'round_end', 'round': t, 't': time.time(), 'eval_s': times['eval']})
        erow = {'round': t, 'test_acc': None if test_acc is None else float(test_acc),
                'best_test_acc': float(best_test_acc),
                'val_acc': None if val_acc is None else float(val_acc),
                'test_stats': test_stats, 'val_stats': val_stats}
        if ext:   # CP-10d 0030: name of the primary metric in test_acc, and the secondary metrics
            from utils.eval_ext import METRIC_NAME
            from utils.datasets_ext import task_kind
            erow.update({'metric': METRIC_NAME[task_kind(args)], 'dataset': args.dataset, 'test_extra': test_extra})
        log.append('eval.jsonl', erow)
        if args.accelerator.is_local_main_process:
            print(f"[PRISM] r={t} loss={train_loss:.4f} test={'-' if test_acc is None else f'{test_acc:.4f}'} "
                  f"val={'-' if val_acc is None else f'{val_acc:.4f}'} "
                  f"lam={np.mean(lams) if lams else float('nan'):.3f} K={np.mean(Ks) if Ks else float('nan'):.3f} "
                  f"up={bytes_up / 2**20:.1f}MB t={times['round']:.1f}s agg={times['aggregate']:.2f}s", flush=True)
        args.accelerator.wait_for_everyone()

    return (best_test_acc, 0.0, 0.0, 0.0), metric_keys
