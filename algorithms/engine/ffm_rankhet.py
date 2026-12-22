"""Rank-heterogeneous baselines HETLoRA, FlexLoRA and FLoRA (CP-10d 0032, docs/BASELINES.md). Registered as
`method: rankhet`, `rankhet_mode: hetlora | flexlora | flora | fedplora`.

The Fed-HeLLo paper compares against these three, but their engines are not in any public code of the authors: the
public Fed-HeLLo (c9cdb5e) has none, and the authors' later Fed-pilot code (TNI-playground/FedFM @ 8e503fa) imports
ffm_fedavg_{hetlora,flora,flexlora}_dropping without publishing them. It does publish the three server aggregators
(Fed-pilot/algorithms/solver/global_aggregator.py: average_lora_hetfl, average_lora_flexlora_dropping,
average_lora_flora_dropping); this engine applies those aggregators' arithmetic exactly (rankhet_weighting 'authors',
default) and reconstructs the client loop the way those aggregators require. rankhet_weighting 'samples' gives the
methods' own papers' sample-size weighting (FLoRA, official ziyaow1010/FederatedLLM: p_k = n_k / n on the stacked
factors and the LoRA scaling alpha / r_k; FlexLoRA: n_k-weighted mean); HETLoRA has only the authors' rule.

Everything else is shared with the fedprism / fedhera engines: data, models (utils/stage_c.py off CIFAR-100), the
private client schedule, every layer trainable through LocalUpdateExactFreeze, the head trained locally and never
uploaded (as every CP-10 arm), evaluation and logging. Per-tier LoRA ranks rankhet_ranks (paper: 1 / 4 / 16 for the
classification tasks, 1 / 1 / 8 for instruction tuning); the global rank R is the model's LoRA rank (16 / 8).

Representation: per q / v module k, `dense[k]` is the global effective weight offset added to the frozen base weight
(as the FedHera port). A client's LoRA factors are installed with utils/fedhera_port.PrefixTail (rank r, all of it
trainable, scaling alpha / r), so a client's effective update is (alpha / r) B A.
  hetlora  global factors gA (R x d_in), gB (d_out x R), dense = (alpha / R) gB gA. A tier-r client starts from the
           first r rows / columns, trains, uploads the factor deltas; the server weights each client by the Frobenius
           norm of B_d A_d of ITS LAST module (average_lora_hetfl, verbatim, including that choice), normalises, and
           adds the zero-padded weighted SUM of the deltas to gA / gB.
  flexlora a tier-r client starts from the rank-r SVD truncation of dense (round 0: peft's default init), trains,
           uploads its factors; the server averages the clients' effective products (uniform: the authors' mean of
           (R / r_i) B_i A_i, which is the same thing in effective units) and keeps the rank-R SVD truncation.
  flora    a tier-r client starts from a fresh default-init rank-r LoRA on base + dense, trains, uploads its factors;
           the server adds the stacked product to dense: authors = sum of B_i A_i (no weights, no alpha / r scaling,
           as average_lora_flora_dropping); samples = sum of p_i (alpha / r_i) B_i A_i (official FLoRA).
  fedplora (Fed-PLoRA, TNI-playground/Fed-PLoRA @ 778c69b, docs/BASELINES.md): P = R parallel rank-1 adapters per
           module (stock peft 0.10.0 adapters 'plora<i>', all active, own dropout each); a tier-r client trains r
           randomly chosen components (the same in every layer), the rest stay frozen at the global value but are in
           the forward; the server averages every component's A / B over the clients whose delta is non-zero
           (average_lora_fedplora). Needs peft >= 0.10.0. Down: all R components; up: the r trained ones.
CP-10d 0041, block S4 "PRISM as a plug-in" (docs/STAGE_D.md, amendment 2026-12-22): rankhet_agg 'prism' (default
'plain') replaces the server average of hetlora / flexlora by the per-module PRISM estimator, configured by the same
keys as the FedPRISM / FedHera+PRISM arms (prism_agg, prism_kalman, prism_stage2; frozen S2 in the configs), with
inclusion probability 1 (every client trains every module at its rank: the allocation is deterministic), one tier,
and the baseline's own client weights as omega:
  hetlora  measurement per client = its zero-padded factor deltas [dA (R x d_in), dB (d_out x R)] (the vector the plain
           rule sums with hetlora_weights); gA / gB += the estimate;
  flexlora measurement per client = its effective product minus the current dense; dense = rank-R SVD truncation of
           (dense + estimate) (the plain rule truncates the weighted mean of the products).
With prism_agg eq3, prism_kalman false, prism_stage2 none the estimate is the omega-weighted mean, i.e. exactly the
plain rule (tests/test_cp10d_0040.py checks the two runs agree). Client side, bytes and everything else unchanged.
Bytes (fp32): up = r (d_in + d_out) 4 per module; down: hetlora / flexlora r (d_in + d_out) 4, flora the stacked factors
of the round's clients, sum_j r_j (d_in + d_out) 4 (sent to every client).
"""
import copy
import os
import time
from fractions import Fraction

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.data_pre_process import load_partition, DatasetSplit
from utils.model_utils import model_setup
from utils.prism import make_generator, PrismLayerState
from utils.prism_log import RunLogger, partition_sha256
from utils.prism_eval import prism_eval
from utils import fedhera_port as fh
from test import test_vit
from utils.mem import on_copy, TRACK as MEM_TRACK, free_between_phases   # CP-10d 0042: per-phase memory
from .ffm_fedavg_depthffm_fim import vit_collate_fn
from .ffm_prism import _cfg, _args_dict, _load_partition_with_holdout, LocalUpdateExactFreeze, VAL_HOLDOUT_SEED
from .ffm_fedhera import lora_modules

RANKHET_DEFAULTS = dict(rankhet_mode=None, rankhet_ranks=None, rankhet_weighting='authors', rankhet_agg='plain')


def _rh_cfg(args):
    c = {k: getattr(args, k, v) for k, v in RANKHET_DEFAULTS.items()}
    if c['rankhet_mode'] not in ('hetlora', 'flexlora', 'flora', 'fedplora'):
        raise ValueError("rankhet_mode must be hetlora, flexlora, flora or fedplora")
    if c['rankhet_weighting'] not in ('authors', 'samples'):
        raise ValueError("rankhet_weighting must be 'authors' or 'samples'")
    if c['rankhet_mode'] in ('hetlora', 'fedplora') and c['rankhet_weighting'] != 'authors':
        raise ValueError('HETLoRA and Fed-PLoRA have only the authors\' aggregation rule (rankhet_weighting authors)')
    if c['rankhet_agg'] not in ('plain', 'prism'):
        raise ValueError("rankhet_agg must be 'plain' or 'prism'")
    if c['rankhet_agg'] == 'prism' and c['rankhet_mode'] not in ('hetlora', 'flexlora'):
        raise ValueError('rankhet_agg prism (block S4) is defined for hetlora and flexlora only')
    if not c['rankhet_ranks'] or len(c['rankhet_ranks']) != len(args.heterogeneous_group):
        raise ValueError('rankhet_ranks needs one LoRA rank per tier')
    c['rankhet_ranks'] = [int(r) for r in c['rankhet_ranks']]
    return c


def hetlora_weights(deltas, keys):
    """average_lora_hetfl's client weights: Frobenius norm of B_d A_d of the client's LAST module (the loop variable
    left over after its per-module loop), normalised over the clients."""
    w = []
    for d in deltas:
        k = [kk for kk in keys if kk in d][-1]
        dA, dB = d[k]
        w.append(float(np.linalg.norm((dB @ dA).numpy(), 'fro')))
    w = np.asarray(w, dtype=np.float64)
    return w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))


def _peft_multi_adapter_ok():
    import peft
    from packaging import version
    if version.parse(peft.__version__) < version.parse('0.10.0'):
        raise RuntimeError(f'rankhet_mode fedplora needs peft >= 0.10.0 (several active LoRA adapters per layer); '
                           f'installed peft {peft.__version__}')


def plora_install(module, gA, gB, train_idx, scale, dropout):
    """Fed-PLoRA's parallel one-rank adapter (plora_func/layer.py, Linear.forward) with stock peft 0.10.0: P rank-1
    LoRA adapters 'plora<i>' on the module, all active, each with its OWN dropout module, so the forward is
    sum_i B_i A_i dropout_i(x) * scale, exactly as theirs (a fresh dropout mask per component). Components outside
    train_idx get requires_grad False (theirs: p.requires_grad = False). The module's 'default' adapter is
    deactivated. Returns the adapter names."""
    from utils.fedhera_port import update_layer_compat
    P = gA.shape[0]
    names = [f'plora{j}' for j in range(P)]
    rng = torch.get_rng_state()     # update_layer's nn.Linear draws from the global CPU RNG; keep the other streams
    for n in names:
        update_layer_compat(module, n, 1, scale, dropout)
    torch.set_rng_state(rng)
    module.set_adapter(names)       # peft 0.10: several active adapters; 'default' leaves the forward
    with torch.no_grad():
        for j, n in enumerate(names):
            wa, wb = module.lora_A[n].weight, module.lora_B[n].weight
            wa.copy_(gA[j:j + 1].to(wa.device, wa.dtype))
            wb.copy_(gB[:, j:j + 1].to(wb.device, wb.dtype))
            module.scaling[n] = float(scale)
    keep = set(int(j) for j in train_idx)
    for j, n in enumerate(names):
        module.lora_A[n].weight.requires_grad_(j in keep)
        module.lora_B[n].weight.requires_grad_(j in keep)
    plora_recompute(module)
    return names


_PLORA_CLASSES = {}


def plora_recompute(module):
    """CP-10d 0042: the smoke's LEDGAR fedplora run ran out of memory on the 95 GB card (92.85 GiB allocated, alone).
    Cause: with stock peft every one of the P = 16 parallel adapters of a module saves its own activations for the
    backward pass, whether its weights train or not (the gradient still flows through it to x): the half-precision
    copy of dropout_i(x) that lora_A's matmul saves plus dropout_i's mask, about 3 bytes per element of x per
    adapter. Measured on the CPU (tests/test_cp10d_0042.py, saved-tensor bytes of a BERT-base training forward):
    +0.48 GB per sample over a plain rank-16 LoRA, i.e. about +62 GB at LEDGAR's batch of 128, on top of the 50-58 GB
    the other LEDGAR arms peak at. Nothing accumulates across clients (the same test: memory is flat).

    Fix, results unchanged: the module's class is switched to a subclass whose forward runs peft 0.10.0's adapter
    loop (verbatim) under torch.utils.checkpoint with use_reentrant=False and preserve_rng_state=True. Non-reentrant
    checkpointing (torch 2.0.1) runs the forward exactly as before and builds the same autograd graph; it only
    replaces the tensors the graph saves by placeholders and recomputes them, with the RNG state of the forward
    restored, the first time the backward needs them. The backward nodes, their order and their inputs are the same,
    so gradients are bitwise the same (tested on the CPU against stock peft over several AdamW steps with dropout;
    the next smoke checks the GPU). The global RNG streams after the step are unchanged (the recomputation runs
    inside fork_rng). Cost: one extra forward of the rank-1 adapters per step (no base-layer work).
    Evaluation (no grad), disabled or merged adapters, mixed-batch adapter_names and DoRA use peft's forward."""
    base = type(module)
    if getattr(base, '_plora_recompute', False):
        return module
    cls = _PLORA_CLASSES.get(base)
    if cls is None:
        cls = type('PloraRecompute' + base.__name__, (base,), {'forward': _plora_forward, '_plora_adapters':
                                                            _plora_adapters, '_plora_recompute': True})
        _PLORA_CLASSES[base] = cls
    module.__class__ = cls
    return module


def _plora_adapters(self, result, x):
    # peft 0.10.0 tuners/lora/layer.py Linear.forward, the loop over the active adapters, verbatim (no DoRA here)
    for active_adapter in self.active_adapters:
        if active_adapter not in self.lora_A.keys():
            continue
        lora_A = self.lora_A[active_adapter]
        lora_B = self.lora_B[active_adapter]
        dropout = self.lora_dropout[active_adapter]
        scaling = self.scaling[active_adapter]
        x = x.to(lora_A.weight.dtype)
        result = result + lora_B(lora_A(dropout(x))) * scaling
    return result


def _plora_forward(self, x, *args, **kwargs):
    from torch.utils.checkpoint import checkpoint
    plain = (self.disable_adapters or self.merged or kwargs.get('adapter_names') is not None
             or not torch.is_grad_enabled()
             or any(getattr(self, 'use_dora', {}).get(a, False) for a in self.active_adapters))
    if plain:
        return super(type(self), self).forward(x, *args, **kwargs)
    self._check_forward_args(x, *args, **kwargs)
    kwargs.pop('adapter_names', None)
    result = self.base_layer(x, *args, **kwargs)
    torch_result_dtype = result.dtype
    result = checkpoint(self._plora_adapters, result, x, use_reentrant=False, preserve_rng_state=True)
    return result.to(torch_result_dtype)


def plora_read(module, P):
    a = torch.cat([module.lora_A[f'plora{j}'].weight.detach().cpu().float() for j in range(P)], 0)
    b = torch.cat([module.lora_B[f'plora{j}'].weight.detach().cpu().float() for j in range(P)], 1)
    return a, b


def average_lora_fedplora_dense(gA, gB, deltas):
    """utils/global_aggregator.average_lora_fedplora (Fed-PLoRA 778c69b, ParallelFedAgg) on the stacked factors:
    for every component's A and B separately, the mean of the client deltas whose SUM is not zero (their filter
    `torch.sum(u) != 0`, verbatim), added to the global value. deltas: list of {key: (dA, dB)} (P rows / cols)."""
    for k in gA:
        P = gA[k].shape[0]
        for j in range(P):
            for which in ('A', 'B'):
                us = [d[k][0][j] if which == 'A' else d[k][1][:, j] for d in deltas if k in d]
                us = [u for u in us if torch.sum(u) != 0]
                if us:
                    m = torch.stack(us).mean(0)
                    if which == 'A':
                        gA[k][j] = gA[k][j] + m
                    else:
                        gB[k][:, j] = gB[k][:, j] + m
    return gA, gB


def ffm_rankhet(args):
    cfg = _cfg(args)
    rcfg = _rh_cfg(args)
    mode = rcfg['rankhet_mode']
    from utils import stage_c
    ext = stage_c.is_ext(args)
    stage_c.check(args, cfg)
    if 'vit' not in args.model and not ext:
        raise NotImplementedError('rankhet: ViT on CIFAR-100, or a Stage C dataset')
    if not cfg['fix_freeze_match']:
        raise ValueError('rankhet trains every layer through LocalUpdateExactFreeze: set fix_freeze_match true')
    tl = {'engine_start': time.time()}
    n_hold = int(cfg['prism_val_holdout'])
    holdout_set, holdout_idx = None, None
    if n_hold > 0:
        parts, holdout_set, holdout_idx = _load_partition_with_holdout(args, n_hold)
    elif ext:
        parts = stage_c.load(args)
    else:
        parts = load_partition(args)
    args, dataset_train, dataset_test, _, _, dict_users, _ = parts
    if ext:
        args, net_glob, global_model, args.dim = stage_c.model(args, {})
        loaders, _ = stage_c.loaders(args, dataset_train, dict_users, None)
    else:
        args, net_glob, global_model, args.dim = model_setup(args)
        loaders = [DataLoader(DatasetSplit(dataset_train, dict_users[i], args), shuffle=True, collate_fn=vit_collate_fn,
                              batch_size=args.batch_size) for i in range(args.num_users)]
    tl['model_ready'] = time.time()
    group_cnt = []
    for g in range(len(args.heterogeneous_group)):
        group_cnt.append(args.num_users - sum(group_cnt) if g == len(args.heterogeneous_group) - 1
                         else int(args.num_users * float(Fraction(args.heterogeneous_group[g]))))
    args.user_groupid_list = []
    for gid, c in enumerate(group_cnt):
        args.user_groupid_list += [gid] * c
    l = args.lora_layer
    args.block_ids_list = [list(range(l)) for _ in range(args.num_users)]   # rank-based methods: every layer
    n_true = [len(dict_users[i]) for i in range(args.num_users)]
    pc = net_glob.peft_config['default']
    alpha, dropout, R = float(pc.lora_alpha), float(pc.lora_dropout), int(pc.r)
    ranks = rcfg['rankhet_ranks']
    if mode == 'fedplora':
        _peft_multi_adapter_ok()
    if max(ranks) > R:
        raise ValueError(f'tier ranks {ranks} exceed the model LoRA rank {R}')

    mods = lora_modules(net_glob, ext)
    keys = sorted(mods)
    if len(keys) != 2 * l:
        raise ValueError(f'expected 2 LoRA modules in each of {l} layers, found {len(keys)}')
    specs = {k: (mods[k].out_features, mods[k].in_features) for k in keys}
    gA = {k: mods[k].lora_A['default'].weight.detach().cpu().float().clone() for k in keys}
    gB = {k: mods[k].lora_B['default'].weight.detach().cpu().float().clone() for k in keys}
    dense = {k: torch.zeros(specs[k], dtype=torch.float32) for k in keys}
    if mode == 'fedplora':
        # P = R rank-1 components; theirs: each A_i kaiming_uniform(a=sqrt(5)) on (1, d_in), B_i = 0, which is the
        # rank-R default init row by row; drawn from the private generator (purpose fedplora_init, round 0)
        g0 = torch.Generator().manual_seed(int(make_generator(int(getattr(args, 'prism_seed', args.seed)), 0,
                                                              'fedplora_init').integers(2 ** 31)))
        for k in keys:
            gA[k], gB[k] = fh.default_lora_init(specs[k][0], specs[k][1], R, g0)
    head_keys = [k for k in global_model if 'classifier' in k]
    pstate = None
    if rcfg['rankhet_agg'] == 'prism':   # CP-10d 0041, block S4: one PRISM state per module, as FedHera + PRISM
        pstate = {k: PrismLayerState(beta_agg=cfg['prism_beta_agg'], kmin=cfg['prism_kmin'], trust=cfg['prism_trust'],
                                     rho=cfg['prism_q_rate'], sigma_mode=cfg['prism_sigma'],
                                     kalman=bool(cfg['prism_kalman']), coast=bool(cfg['prism_kalman_coast']),
                                     stage2=cfg['prism_stage2'], ess_guard=bool(cfg['prism_ess_guard'])) for k in keys}

    def prism_step(k, rows, omega):
        """PRISM estimate for module k from the clients' measurement vectors (pi = 1, one tier)."""
        n_ = len(rows)
        return pstate[k].step(torch.stack(rows), np.asarray(omega, dtype=np.float64), np.ones(n_),
                              np.zeros(n_, dtype=int), mode=cfg['prism_agg'], round_=t)

    def eff_dense():
        if mode in ('hetlora', 'fedplora'):   # fedplora: sum_i (alpha / R) B_i A_i, per-component scale alpha / R
            return {k: (alpha / R) * (gB[k] @ gA[k]) for k in keys}
        return dense

    work = copy.deepcopy(net_glob)          # base weights + offset; its own LoRA is replaced per client / zeroed
    wmods = lora_modules(work, ext)
    base_w = {k: wmods[k].weight.detach().clone() for k in keys}
    head0 = {k: v.detach().clone() for k, v in work.state_dict().items() if k in head_keys}

    def net_with(offset, zero_lora=True):
        with torch.no_grad():
            for k in keys:
                wmods[k].weight.copy_(base_w[k] + offset[k].to(base_w[k].device, base_w[k].dtype))
                if zero_lora:
                    wmods[k].lora_B['default'].weight.zero_()
            sd = work.state_dict()
            for k in head_keys:
                sd[k].copy_(head0[k])
        return work

    pseed = int(getattr(args, 'prism_seed', args.seed))
    rep = int(getattr(args, 'prism_repeat', 0))
    run_dir = cfg['prism_out'] or os.path.join(args.log_path, 'prism')
    if os.environ.get('FEDPRISM_RUN_TAG'):
        run_dir = f"{run_dir}_{os.environ['FEDPRISM_RUN_TAG']}"
    if rep:
        run_dir = f'{run_dir}_rep{rep}'
    log = RunLogger(run_dir, enabled=args.accelerator.is_local_main_process)
    print(f'[PRISM] run_dir {os.path.abspath(run_dir)}', flush=True)
    link = os.environ.get('FEDPRISM_LINK')
    if link and args.accelerator.is_local_main_process:
        os.makedirs(os.path.dirname(os.path.abspath(link)), exist_ok=True)
        if os.path.islink(link):
            os.remove(link)
        os.symlink(os.path.abspath(run_dir), link)
    log.manifest(_args_dict(args),
                 {'prism': cfg, 'rankhet': rcfg, 'engine': 'rankhet',
                  'aggregators_upstream': 'TNI-playground/FedFM@8e503faf703eba105222322f114c2470b6e8b784 '
                                          'Fed-pilot/algorithms/solver/global_aggregator.py',
                  'fedplora_upstream': 'TNI-playground/Fed-PLoRA@778c69b' if mode == 'fedplora' else None,
                  'global_rank': R, 'n_i': n_true, 'tier': args.user_groupid_list,
                  'partition_sha256': partition_sha256(dict_users),
                  'val_holdout': None if holdout_idx is None else
                  {'n': int(len(holdout_idx)), 'seed': VAL_HOLDOUT_SEED,
                   'sha256_indices': __import__('hashlib').sha256(np.asarray(holdout_idx, np.int64).tobytes()).hexdigest()}})
    for k, v in tl.items():
        log.append('timeline.jsonl', {'event': k, 't': v})
    best = 0.0
    metric_keys = {'Accuracy': 0, 'F1': 0, 'Macro_F1': 0, 'Micro_F1': 0}
    solver = LocalUpdateExactFreeze(args=args)

    for t in range(args.round):
        times = {}
        t0 = time.time()
        log.append('timeline.jsonl', {'event': 'round_start', 'round': t, 't': t0})
        if cfg['fix_lr_decay']:
            if (t + 1) % args.lr_step_size == 0:
                args.local_lr = args.local_lr * args.decay_weight
        else:
            if t+1 % args.lr_step_size == 0:   # noqa: E228  (CP-0 4.1, as every arm when the fix is off)
                args.local_lr = args.local_lr * args.decay_weight
        if cfg['prism_schedule'] == 'global':
            selected = list(np.random.choice(range(args.num_users), args.num_selected_users, replace=False))
        else:
            selected = list(make_generator(pseed, t, 'schedule').choice(args.num_users, args.num_selected_users,
                                                                        replace=False))
        usv = fh.svd_all(dense) if (mode == 'flexlora' and t > 0) else None
        # hetlora / flexlora: the global update reaches the client as its LoRA factors on the frozen base weights;
        # flora: merged into the base weights, with a fresh LoRA on top
        client_base = dense if mode == 'flora' else {k: torch.zeros_like(dense[k]) for k in keys}
        uploads, losses, weights = [], [], []
        bytes_up = bytes_down = 0
        MEM_TRACK.start_round()
        MEM_TRACK.begin('train')
        t2 = time.time()
        pgen = make_generator(pseed, t, 'fedplora_init') if mode == 'fedplora' else None
        for i in selected:
            g = args.user_groupid_list[i]
            r = ranks[g]
            if mode == 'fedplora':
                # theirs: random.sample(range(P), P - n_g) frozen, the same set in every layer (multirandom False)
                train_idx = sorted(int(x) for x in pgen.choice(R, r, replace=False))
                model = copy.deepcopy(net_with(client_base))
                cm = lora_modules(model, ext)
                for k in keys:
                    plora_install(cm[k], gA[k], gB[k], train_idx, alpha / R, dropout)
                    bytes_down += (specs[k][0] + specs[k][1]) * R * 4
                _, loss, _ = solver.lora_tuning(model=model, ldr_train=loaders[i], args=args,
                                                client_index=len(uploads), client_real_id=i, round=t, hete_group_id=g)
                up = {}
                for k in keys:
                    a, b = plora_read(cm[k], R)
                    dA, dB = torch.zeros_like(gA[k]), torch.zeros_like(gB[k])
                    # frozen components are not trained: their delta is exactly zero (not a dtype round trip), so
                    # the aggregator's zero filter drops them as in theirs
                    dA[train_idx] = a[train_idx] - gA[k][train_idx]
                    dB[:, train_idx] = b[:, train_idx] - gB[k][:, train_idx]
                    up[k] = (dA, dB)
                    bytes_up += (specs[k][0] + specs[k][1]) * r * 4
                uploads.append((i, r, up))
                weights.append(n_true[i])
                if loss:
                    losses.append(float(loss))
                del model
                MEM_TRACK.client()
                continue
            model = copy.deepcopy(net_with(client_base))
            cm = lora_modules(model, ext)
            pt = fh.PrefixTail()
            init = {}
            gen = torch.Generator().manual_seed(int(make_generator(pseed, t, 'rankhet_init').integers(2 ** 31)) + int(i))
            for k in keys:
                if mode == 'hetlora':
                    a, b = gA[k][:r].clone(), gB[k][:, :r].clone()
                elif mode == 'flexlora' and usv is not None:
                    a, b = fh.svd_push(usv[k], r, alpha)
                else:
                    a, b = fh.default_lora_init(specs[k][0], specs[k][1], r, gen)
                init[k] = (a.clone(), b.clone())
                pt.install(cm[k], k, a, b, r, r, alpha, dropout)
                bytes_down += (specs[k][0] + specs[k][1]) * r * 4
            _, loss, _ = solver.lora_tuning(model=model, ldr_train=loaders[i], args=args, client_index=len(uploads),
                                            client_real_id=i, round=t, hete_group_id=g)
            fac = pt.full_factors()
            pt.remove()
            up = {}
            for k in keys:
                a, b, sc = fac[k]
                if mode == 'hetlora':
                    up[k] = (a - init[k][0], b - init[k][1])          # factor deltas (zero-padded on the server)
                else:
                    up[k] = (a, b, sc)
                bytes_up += (specs[k][0] + specs[k][1]) * r * 4
            uploads.append((i, r, up))
            weights.append(n_true[i])
            if loss:
                losses.append(float(loss))
            del model
            MEM_TRACK.client()
        if mode == 'flora':   # every client downloads the stacked factors of the round (instead of r_i each)
            stacked = sum(r for _, r, _ in uploads)
            bytes_down = len(uploads) * sum((specs[k][0] + specs[k][1]) * stacked * 4 for k in keys)
        times['train'] = time.time() - t2
        MEM_TRACK.end('train')

        t3 = time.time()
        before = {k: v.clone() for k, v in eff_dense().items()}
        n = np.asarray(weights, dtype=np.float64)
        p = n / n.sum()
        if mode == 'fedplora':
            average_lora_fedplora_dense(gA, gB, [u for _, _, u in uploads])
        elif mode == 'hetlora' and pstate is not None:
            w = hetlora_weights([u for _, _, u in uploads], keys)
            for k in keys:
                rows = []
                for _, r, u in uploads:
                    dA, dB = u[k]
                    pA, pB = torch.zeros_like(gA[k]), torch.zeros_like(gB[k])
                    pA[:r], pB[:, :r] = dA, dB
                    rows.append(torch.cat([pA.reshape(-1), pB.reshape(-1)]).double())
                upd = prism_step(k, rows, w)
                if upd is not None:
                    na = gA[k].numel()
                    gA[k] += upd[:na].reshape(gA[k].shape).float()
                    gB[k] += upd[na:].reshape(gB[k].shape).float()
        elif mode == 'flexlora' and pstate is not None:
            ww = np.full(len(uploads), 1.0 / len(uploads)) if rcfg['rankhet_weighting'] == 'authors' else p
            for k in keys:
                prev = dense[k].double()
                upd = prism_step(k, [(fh.product(u[k]).double() - prev).reshape(-1) for _, _, u in uploads], ww)
                avg = prev + upd.reshape(prev.shape) if upd is not None else prev
                uu, ss, vh = torch.linalg.svd(avg.float(), full_matrices=False)
                dense[k] = (uu[:, :R] * ss[:R]) @ vh[:R]
        elif mode == 'hetlora':
            w = hetlora_weights([u for _, _, u in uploads], keys)
            for wi, (_, r, u) in zip(w, uploads):
                for k in keys:
                    dA, dB = u[k]
                    gA[k][:r] += float(wi) * dA
                    gB[k][:, :r] += float(wi) * dB
        elif mode == 'flexlora':
            ww = np.full(len(uploads), 1.0 / len(uploads)) if rcfg['rankhet_weighting'] == 'authors' else p
            for k in keys:
                avg = sum(float(wi) * fh.product(u[k]) for wi, (_, _, u) in zip(ww, uploads))
                uu, ss, vh = torch.linalg.svd(avg.float(), full_matrices=False)
                dense[k] = (uu[:, :R] * ss[:R]) @ vh[:R]
        else:
            for wi, (_, r, u) in zip(p, uploads):
                for k in keys:
                    a, b, sc = u[k]
                    if rcfg['rankhet_weighting'] == 'authors':
                        dense[k] = dense[k] + b @ a                    # stacked B A, no weights, no alpha / r
                    else:
                        dense[k] = dense[k] + float(wi) * sc * (b @ a)
        times['aggregate'] = time.time() - t3
        after = eff_dense()
        upd_norm = float(torch.sqrt(sum(((after[k] - before[k]) ** 2).sum() for k in keys)))

        free_between_phases()
        MEM_TRACK.begin('eval')
        t4 = time.time()
        net = net_with(after)
        net.eval()
        if cfg['prism_eval_isolate_rng']:
            rng_cpu = torch.get_rng_state()
            rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        do_test = (cfg['prism_eval_schedule'] == 'every' or (t + 1) % int(cfg['prism_eval_test_every']) == 0
                   or t >= args.round - int(cfg['prism_eval_test_last']))
        test_acc = test_extra = test_stats = val_acc = val_stats = None
        if do_test and ext:
            test_acc, test_extra = stage_c.evaluate(copy.deepcopy(net), dataset_test, args, t,
                                                    stats=bool(cfg['prism_eval_stats']))
        elif do_test and cfg['prism_eval_stats']:
            test_acc, test_stats = prism_eval(copy.deepcopy(net), dataset_test, args, t)
        elif do_test:
            test_acc, _ = on_copy(test_vit, net, dataset_test, args, t)
        if holdout_set is not None:
            if cfg['prism_eval_stats']:
                val_acc, val_stats = prism_eval(copy.deepcopy(net), holdout_set, args, t)
            else:
                val_acc, _ = on_copy(test_vit, net, holdout_set, args, t)
        if cfg['prism_eval_isolate_rng']:
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state_all(rng_cuda)
        if test_acc is not None and test_acc > best:
            best = test_acc
            metric_keys['Accuracy'] = 1
        times['eval'] = time.time() - t4
        MEM_TRACK.end('eval')
        times['round'] = time.time() - t0
        train_loss = float(np.mean(losses)) if losses else float('nan')
        log.append('rounds.jsonl', {
            'round': t, 'selected': [int(i) for i in selected], 'lr': args.local_lr, 'train_loss': train_loss,
            'bytes_up': int(bytes_up), 'bytes_down': int(bytes_down), 'rankhet_mode': mode,
            'mem': MEM_TRACK.take(),
            'rankhet_agg': rcfg['rankhet_agg'],
            'prism': ({k: {x: v for x, v in (pstate[k].last or {}).items() if isinstance(v, (int, float, bool))}
                       for k in keys[:2]} if pstate is not None else None),
            'ranks': {str(g): r for g, r in enumerate(ranks)}, 'client_ranks': [int(r) for _, r, _ in uploads],
            'update_norm': upd_norm, 'times_s': times})
        log.append('timeline.jsonl', {'event': 'round_end', 'round': t, 't': time.time(), 'eval_s': times['eval']})
        erow = {'round': t, 'test_acc': None if test_acc is None else float(test_acc), 'best_test_acc': float(best),
                'val_acc': None if val_acc is None else float(val_acc), 'test_stats': test_stats,
                'val_stats': val_stats}
        if ext:
            from utils.eval_ext import METRIC_NAME
            from utils.datasets_ext import task_kind
            erow.update({'metric': METRIC_NAME[task_kind(args)], 'dataset': args.dataset, 'test_extra': test_extra})
        log.append('eval.jsonl', erow)
        if args.accelerator.is_local_main_process:
            print(f"[RANKHET {mode}] r={t} loss={train_loss:.4f} test={'-' if test_acc is None else f'{test_acc:.4f}'} "
                  f"up={bytes_up / 2**20:.1f}MB down={bytes_down / 2**20:.1f}MB t={times['round']:.1f}s", flush=True)
        args.accelerator.wait_for_everyone()
    return (best, 0.0, 0.0, 0.0), metric_keys
