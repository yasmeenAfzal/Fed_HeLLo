"""FedHera baseline on ViT / CIFAR-100 (CP-10d 0018). A port of FedHera (https://github.com/shock-xiaoke/FedHera,
commit 13ea5c1, Apache-2.0; algorithm pieces in utils/fedhera_port.py) into this code base, so that it shares the
data, partition, tiers, client schedule, local optimiser, validation hold-out, evaluation, logging and drift metrics
of every other CP-10 arm. Every deviation from their code is listed in docs/FEDHERA_PORT.md.

Per round t:
  1. server: SVD of the dense global update Delta W per module (query, value of 12 layers) (t > 0);
  2. per selected client: water-filling r_tot (download budget) then r_main (step budget) per module; push
     B, A = first r_tot SVD components; ATW scales the tail (components r_main..r_tot) by sqrt(lambda_i);
     prefix (r_main) trainable, tail frozen, scaling alpha / r_tot (round 0: plain rank-fedhera_r0 LoRA on every
     module, default init, as theirs before the first push);
  3. local training with the shared exact-freeze local update (every layer trainable);
  4. server: fedhera_agg 'fedhera' (theirs, server_agg 'unbiased'):
         Delta W += sum_i w_i (s_i B_i A_i - s_i^0 B_i^0 A_i^0), w_i = n_i / sum_selected n
     or 'prism' (FedHera + PRISM aggregation): per module, the PRISM estimator (prism_agg, prism_kalman,
     prism_stage2 as in the FedPRISM arm) over the contributors C_l = {i: r_main,il > 0} with inclusion
     probability 1 (water-filling is deterministic), Delta W += its output;
     ATW scores s_i = cos(latest upload of client i, Delta W) for every client that has uploaded, stamped t;
  5. evaluation of the global model base + Delta W (LoRA adapter zero), as the other arms.

Config keys (defaults): fedhera_tiers 'matched' (M1: per-tier r_tot = our upload of that tier spread over all modules,
r_main = r_tot x their native ratio; main: 1/8, 2/12, 4/16 = our upload 192 / 288 / 384 columns) | 'native' (M2: 4/32, 8/48, 16/64); fedhera_safety 1.0 (M1) or 1.1 (theirs);
fedhera_atw true; fedhera_atw_temperature 2.0; fedhera_r0 8 (their lora_r default); fedhera_agg 'fedhera' | 'prism'.
CP-10d 0044 (Stage D block S5, "is PRISM just momentum?"): server_momentum m > 0 with fedhera_agg 'fedhera' applies
FedAvgM to the dense update, as the FedPRISM engine does on the LoRA update: s_t = sum_i w_i Delta_i (FedHera's sum),
b_t = m b_{t-1} + s_t (b_0 = s_0), Delta W += server_lr b_t. server_momentum 0 (default): the code path is unchanged.
CP-10d 0046 (development sweep, docs/SWEEP_D.md): fedhera_d_beta > 0 adds FedHera-D, the drift-corrected local step
of utils/fedhera_d.py (the applied dense update of the previous round, mapped onto each client's prefix factors, mixed
into the prefix gradients). fedhera_d_beta 0 (default): no hook, the code path is unchanged.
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
from utils.prism_log import partition_sha256
from utils.prism import make_generator, PrismLayerState
from utils.prism_log import RunLogger
from utils.prism_eval import prism_eval
from utils import fedhera_port as fh
from test import test_vit
from utils.mem import on_copy, TRACK as MEM_TRACK, free_between_phases   # CP-10d 0042: per-phase memory
from .ffm_fedavg_depthffm_fim import vit_collate_fn
from .ffm_prism import (_cfg, _args_dict, _load_partition_with_holdout, LocalUpdateExactFreeze, VAL_HOLDOUT_SEED)

FEDHERA_DEFAULTS = dict(fedhera_tiers='matched', fedhera_safety=None, fedhera_atw=True, fedhera_atw_temperature=2.0,
                        fedhera_r0=8, fedhera_agg='fedhera',
                        fedhera_agg_renorm=False, fedhera_agg_exclude_tail=False,   # CP-10d 0045 (S5), FedHera sum only
                        fedhera_d_beta=0.0,   # CP-10d 0046: drift-corrected client step (utils/fedhera_d.py), 0 = off
                        # CP-10d 0052 (utils/fisher.py): F1 Fisher-weighted proximal term (0 = off), F2 Fisher-weighted
                        # server merge (off); both need the Fisher factors of the last local epoch
                        fedhera_fcurv_mu=0.0, fedhera_fisheragg=False, fedhera_fisheragg_eps=1e-3)
_MOD_RE = re.compile(r'layer\.(\d+)\.attention\.attention\.(query|value)$')
# CP-10d 0030: the same modules in BERT (LEDGAR) and the two causal LMs (LLaMA-style, OPT); used only off CIFAR-100
_MOD_RE_EXT = re.compile(r'layers?\.(\d+)\.(?:attention\.attention|attention\.self|self_attn)\.(query|value|q_proj|v_proj)$')


def _fh_cfg(args):
    c = {k: getattr(args, k, v) for k, v in FEDHERA_DEFAULTS.items()}
    if c['fedhera_tiers'] not in ('matched', 'native'):
        raise ValueError("fedhera_tiers must be 'matched' or 'native'")
    if c['fedhera_agg'] not in ('fedhera', 'prism'):
        raise ValueError("fedhera_agg must be 'fedhera' or 'prism'")
    if c['fedhera_safety'] is None:
        c['fedhera_safety'] = 1.0 if c['fedhera_tiers'] == 'matched' else 1.1
    # CP-10d 0044: FedAvgM on the dense update, defined for FedHera's own aggregation only
    c['server_momentum'] = float(getattr(args, 'server_momentum', 0.0) or 0.0)
    c['server_lr'] = float(getattr(args, 'server_lr', 1.0) if getattr(args, 'server_lr', None) is not None else 1.0)
    if not 0.0 <= c['server_momentum'] < 1.0:
        raise ValueError('server_momentum must be in [0, 1)')
    if c['server_momentum'] == 0.0 and c['server_lr'] != 1.0:
        raise ValueError('server_lr without server_momentum is not defined in the FedHera port')
    if c['server_momentum'] > 0.0 and c['fedhera_agg'] != 'fedhera':
        raise ValueError("server_momentum (FedAvgM) is defined with fedhera_agg 'fedhera' only")
    c['fedhera_agg_renorm'], c['fedhera_agg_exclude_tail'] = bool(c['fedhera_agg_renorm']), bool(c['fedhera_agg_exclude_tail'])
    if (c['fedhera_agg_renorm'] or c['fedhera_agg_exclude_tail']) and c['fedhera_agg'] != 'fedhera':
        raise ValueError("fedhera_agg_renorm / fedhera_agg_exclude_tail are defined with fedhera_agg 'fedhera' only")
    c['fedhera_d_beta'] = float(c['fedhera_d_beta'] or 0.0)
    if not 0.0 <= c['fedhera_d_beta'] < 1.0:
        raise ValueError('fedhera_d_beta must be in [0, 1)')
    c['fedhera_fcurv_mu'] = float(c['fedhera_fcurv_mu'] or 0.0)
    c['fedhera_fisheragg'] = bool(c['fedhera_fisheragg'])
    c['fedhera_fisheragg_eps'] = float(c['fedhera_fisheragg_eps'])
    if c['fedhera_fcurv_mu'] < 0:
        raise ValueError('fedhera_fcurv_mu must be >= 0')
    if not c['fedhera_fisheragg_eps'] > 0:
        raise ValueError('fedhera_fisheragg_eps must be > 0')
    if c['fedhera_fisheragg'] and (c['server_momentum'] > 0 or c['fedhera_agg_renorm'] or c['fedhera_agg_exclude_tail']):
        raise ValueError('fedhera_fisheragg replaces the plain FedHera sum: not with server_momentum, '
                         'fedhera_agg_renorm or fedhera_agg_exclude_tail')
    if (c['fedhera_fisheragg'] or c['fedhera_fcurv_mu'] > 0) and c['fedhera_d_beta'] > 0:
        raise ValueError('fedhera_d_beta (dropped, docs/SWEEP_D.md amendment 2026-12-24) is not combined with F1 / F2')
    c['fisher'] = c['fedhera_fisheragg'] or c['fedhera_fcurv_mu'] > 0
    return c


def fedhera_server_update(dense, deltas, w, momentum=0.0, server_lr=1.0, buf=None, renorm=False, exclude_tail=False):
    """FedHera's server rule (fedhera_agg 'fedhera'), in place on `dense`: Delta W += sum_i w_i Delta_i over every upload.
    momentum > 0 (CP-10d 0044): FedAvgM on that sum, b = momentum b + sum (b = sum the first time; `buf` holds b per
    module), Delta W += server_lr b for every module (modules without uploads: sum 0, b decays and is still applied, as
    the FedPRISM engine's FedAvgM).
    CP-10d 0045 (S5, the two changes of PRISM's mean against FedHera's sum, per module k; deltas carry r_main per client):
      exclude_tail  only clients with r_main_ik > 0 enter the sum of module k (tail-only uploads left out);
      renorm        the weights of module k are renormalised over the clients entering it, w_i / sum w_j;
    both = PRISM's contributor-renormalised mean (ALGORITHM.md A5'). Off (default): the statements below run unchanged."""
    if momentum <= 0 and not renorm and not exclude_tail:
        for wi, (_, d, _) in zip(w, deltas):
            for k, v in d.items():
                dense[k] = dense[k] + float(wi) * v
        return
    step = {k: torch.zeros_like(v) for k, v in dense.items()}
    if renorm or exclude_tail:
        for k in dense:
            rows = [(float(wi), d[k]) for wi, (_, d, rm) in zip(w, deltas)
                    if k in d and (not exclude_tail or rm[k] > 0)]
            tot = sum(wi for wi, _ in rows) if renorm else 1.0
            for wi, v in rows:
                step[k] = step[k] + (wi / tot) * v
    else:
        for wi, (_, d, _) in zip(w, deltas):
            for k, v in d.items():
                step[k] = step[k] + float(wi) * v
    if momentum <= 0:
        for k in dense:
            dense[k] = dense[k] + step[k]
        return
    for k in dense:
        buf[k] = momentum * buf[k] + step[k] if k in buf else step[k]
        dense[k] = dense[k] + float(server_lr) * buf[k]


def fisher_prism_rows(deltas, w, fisher_up, keys, eps):
    """CP-10d 0052 (F2 + PRISM, utils/fisher.py): a copy of `deltas` in which, for every module, the Delta_i of the
    clients that trained it (r_main > 0, the rows PRISM's branch takes) are replaced by alpha_i o Delta_i. A module
    where a contributor has no factors keeps its rows; equal factors give the rows unchanged (alpha_i = 1)."""
    from utils import fisher as fz
    new = [(i, dict(d), rm) for i, d, rm in deltas]
    for k in keys:
        idx = [j for j, (_, d, rm) in enumerate(deltas) if k in d and rm[k] > 0]
        fs = [fisher_up[j].get(k) for j in idx]
        if not idx or any(f is None for f in fs):
            continue
        rows = fz.fisher_rows([deltas[j][1][k] for j in idx], [w[j] for j in idx], fs, eps)
        for j, r in zip(idx, rows):
            new[j][1][k] = r
    return new


def lora_modules(net, ext=False):
    """{(layer, 'query'|'value'): peft LoRA Linear} of a peft ViT (ext: also BERT, LLaMA-style and OPT models, whose
    modules are 'query' / 'value' or 'q_proj' / 'v_proj')."""
    out = {}
    rx = _MOD_RE_EXT if ext else _MOD_RE
    for name, m in net.named_modules():
        mm = rx.search(name)
        if mm and hasattr(m, 'lora_A') and hasattr(m, 'update_layer'):
            out[(int(mm.group(1)), mm.group(2))] = m
    return out


def ffm_fedhera(args):
    cfg = _cfg(args)
    fcfg = _fh_cfg(args)
    from utils import stage_c
    ext = stage_c.is_ext(args)   # CP-10d 0030; the CIFAR-100 path is unchanged
    stage_c.check(args, cfg)
    if 'vit' not in args.model and not ext:
        raise NotImplementedError('the FedHera port supports the ViT path only')
    if not cfg['fix_freeze_match']:
        raise ValueError('the FedHera port trains every layer through LocalUpdateExactFreeze: set fix_freeze_match true')
    tl = {'engine_start': time.time()}
    n_hold = int(cfg['prism_val_holdout'])
    holdout_set, holdout_idx = None, None
    if n_hold > 0:
        parts, holdout_set, holdout_idx = _load_partition_with_holdout(args, n_hold)
    elif ext:
        parts = stage_c.load(args)
    else:
        parts = load_partition(args)
    args, dataset_train, dataset_test, dataset_val, dataset_public, dict_users, dataset_fim = parts
    if ext:
        args, net_glob, global_model, args.dim = stage_c.model(args, {})
    else:
        args, net_glob, global_model, args.dim = model_setup(args)
    tl['model_ready'] = time.time()
    if ext:
        loaders, _ = stage_c.loaders(args, dataset_train, dict_users, None)
    else:
        loaders = [DataLoader(DatasetSplit(dataset_train, dict_users[i], args), shuffle=True, collate_fn=vit_collate_fn,
                              batch_size=args.batch_size) for i in range(args.num_users)]
    group_cnt = []
    for g in range(len(args.heterogeneous_group)):
        group_cnt.append(args.num_users - sum(group_cnt) if g == len(args.heterogeneous_group) - 1
                         else int(args.num_users * float(Fraction(args.heterogeneous_group[g]))))
    args.user_groupid_list = []
    for gid, c in enumerate(group_cnt):
        args.user_groupid_list += [gid] * c
    l = args.lora_layer
    args.block_ids_list = [list(range(l)) for _ in range(args.num_users)]   # FedHera: every layer trainable
    n_true = [len(dict_users[i]) for i in range(args.num_users)]
    pc = net_glob.peft_config['default']
    alpha, dropout = float(pc.lora_alpha), float(pc.lora_dropout)

    mods = lora_modules(net_glob, ext)
    keys = sorted(mods)
    if len(keys) != 2 * l:
        raise ValueError(f'expected query and value LoRA in {l} layers, found {len(keys)} modules')
    specs = {k: (mods[k].out_features, mods[k].in_features) for k in keys}
    dense = {k: torch.zeros(specs[k], dtype=torch.float32) for k in keys}
    tiers = fh.tier_targets(fcfg['fedhera_tiers'],
                            {g: int(getattr(args, f'heterogeneous_group{g}_lora')) for g in range(len(group_cnt))},
                            int(pc.r), l)
    budget = {g: fh.tier_budget(specs, tiers[g][0], tiers[g][1], float(fcfg['fedhera_safety'])) for g in tiers}
    pstate = None
    if fcfg['fedhera_agg'] == 'prism':
        pstate = {k: PrismLayerState(beta_agg=cfg['prism_beta_agg'], kmin=cfg['prism_kmin'], trust=cfg['prism_trust'],
                                     rho=cfg['prism_q_rate'], sigma_mode=cfg['prism_sigma'],
                                     kalman=bool(cfg['prism_kalman']), coast=bool(cfg['prism_kalman_coast']),
                                     stage2=cfg['prism_stage2'], ess_guard=bool(cfg['prism_ess_guard'])) for k in keys}
    atw_stats, last_upload = {}, {}
    momentum_buf = {}   # CP-10d 0044: FedAvgM buffer per module (server_momentum > 0 only)
    corr = None         # CP-10d 0046: FedHera-D (fedhera_d_beta > 0 only)
    if fcfg['fedhera_d_beta'] > 0:
        from utils.fedhera_d import FactorDirection
        corr = FactorDirection(fcfg['fedhera_d_beta'])
    curv, fisher_g = None, {}   # CP-10d 0052: F1 hook builder and the global Fisher F_g (utils/fisher.py)
    if fcfg['fisher']:
        from utils import fisher as fz
        if fcfg['fedhera_fcurv_mu'] > 0:
            curv = fz.Curvature(fcfg['fedhera_fcurv_mu'])
    fisher_const = os.environ.get('FEDPRISM_TEST_FISHER_CONSTANT') == '1'   # tests only: every F_i = 1
    head_keys = [k for k in global_model if 'classifier' in k]
    head_state = {k: global_model[k].detach().cpu().clone() for k in head_keys}

    # evaluation model: base weights + Delta W, the default adapter contributes 0
    eval_net = copy.deepcopy(net_glob)
    eval_mods = lora_modules(eval_net, ext)
    base_w = {k: eval_mods[k].weight.detach().clone() for k in keys}
    with torch.no_grad():
        for k in keys:
            eval_mods[k].lora_B['default'].weight.zero_()

    def global_net():
        with torch.no_grad():
            for k in keys:
                eval_mods[k].weight.copy_(base_w[k] + dense[k].to(base_w[k].device, base_w[k].dtype))
            sd = eval_net.state_dict()
            for k in head_keys:
                sd[k].copy_(head_state[k].to(sd[k].device, sd[k].dtype))
        return eval_net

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
                 {'prism': cfg, 'fedhera': fcfg, 'engine': 'fedhera_port',
                  'fedhera_upstream': 'shock-xiaoke/FedHera@13ea5c1aa3741b0021a7fe0bce5cfaea390df072',
                  'fedhera_budgets': {str(g): b for g, b in budget.items()},
                  'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'),
                  'n_i': n_true, 'tier': args.user_groupid_list,
                  'partition_sha256': partition_sha256(dict_users),   # V6, logging only
                  'val_holdout': None if holdout_idx is None else
                  {'n': int(len(holdout_idx)), 'seed': VAL_HOLDOUT_SEED,
                   'sha256_indices': __import__('hashlib').sha256(np.asarray(holdout_idx, np.int64).tobytes()).hexdigest()}})
    drift = None
    if cfg['prism_drift']:
        from utils.drift import DriftTracker, LowRank
        drift = DriftTracker(net_glob, rank=cfg['prism_drift_rank'], save_rounds=cfg['prism_drift_save_rounds'],
                             run_dir=run_dir if args.accelerator.is_local_main_process else None)
    for k, v in tl.items():
        log.append('timeline.jsonl', {'event': k, 't': v})
    best_test_acc = 0.0
    metric_keys = {'Accuracy': 0, 'F1': 0, 'Macro_F1': 0, 'Micro_F1': 0}
    local_solver = LocalUpdateExactFreeze(args=args)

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
        usv = fh.svd_all(dense) if t > 0 else None
        times['svd'] = time.time() - t0
        if drift is not None:
            drift.reset()
            drift.keys, drift.layers = keys, sorted(set(j for j, _ in keys))
            oracle_start = copy.deepcopy(global_net())
        dense_before = {k: v.clone() for k, v in dense.items()}
        MEM_TRACK.start_round()
        MEM_TRACK.begin('train')
        t2 = time.time()
        deltas, weights, losses, head_updates, ranks, lambdas = [], [], [], [], [], []
        bytes_up = bytes_down = bytes_down_theirs = 0
        fisher_up, bytes_fisher_up, bytes_fisher_down = [], 0, 0
        for i in selected:
            g = args.user_groupid_list[i]
            model = copy.deepcopy(net_glob)
            with torch.no_grad():
                sd = model.state_dict()
                for k in head_keys:
                    sd[k].copy_(head_state[k].to(sd[k].device, sd[k].dtype))
            cm = lora_modules(model, ext)
            pt = fh.PrefixTail()
            init = {}
            if usv is None:   # round 0: plain rank-r0 LoRA (default init) on every module, as theirs before a push
                r0 = max(1, min(int(fcfg['fedhera_r0']), int(tiers[g][1])))   # capped at the tier's r_tot (M1 budget)
                r_tot = {k: r0 for k in keys}
                r_main = dict(r_tot)
                lam = 1.0
                gen = torch.Generator().manual_seed(int(make_generator(pseed, t, 'fedhera_init').integers(2 ** 31)
                                                        + int(i)))
                for k in keys:
                    a, b = fh.default_lora_init(specs[k][0], specs[k][1], r0, gen)
                    pt.install(cm[k], k, a, b, r0, r0, alpha, dropout)
                    init[k] = (a.clone(), b.clone(), alpha / r0)
            else:
                r_tot, r_main = fh.allocate(usv, specs, budget[g])
                lam = fh.atw_lambda(atw_stats.get(i), t - 1, fcfg['fedhera_atw_temperature']) \
                    if fcfg['fedhera_atw'] else 1.0
                for k in keys:
                    rt, rm = int(r_tot[k]), int(r_main[k])
                    if rt <= 0:
                        pt.install(cm[k], k, torch.zeros(0, specs[k][1]), torch.zeros(specs[k][0], 0), 0, 0, alpha,
                                   dropout)
                        continue
                    a, b = fh.svd_push(usv[k], rt, alpha)
                    init[k] = (a.clone(), b.clone(), alpha / rt)            # their init: the unscaled push
                    if lam < 0.999 and rm < rt:                             # ATW: tail scaled by sqrt(lambda)
                        a, b = a.clone(), b.clone()
                        a[rm:] *= lam ** 0.5
                        b[:, rm:] *= lam ** 0.5
                    pt.install(cm[k], k, a, b, rm, rt, alpha, dropout)
                    bytes_down += (specs[k][0] + specs[k][1]) * rt * 4
                    bytes_down_theirs += (specs[k][0] + specs[k][1]) * rt * fh.BYTES_DOWN_MAIN
            ranks.append({'client': int(i), 'tier': int(g), 'r_tot': int(sum(r_tot.values())),
                          'r_main': int(sum(r_main.values())), 'modules_trained': int(sum(1 for v in r_main.values() if v > 0))})
            lambdas.append(lam)
            c_ep, o_ep = [], []
            if drift is not None:
                rng_start = drift.rng_get()
                start_f = pt.full_factors()

                def hook(m, epoch, pt=pt, start_f=start_f, store=c_ep):
                    now = pt.full_factors()
                    store.append({k: LowRank(torch.cat([now[k][2] * now[k][1], -start_f[k][2] * start_f[k][1]], 1).double(),
                                             torch.cat([now[k][0], start_f[k][0]], 0).double())
                                  for k in keys if k in now and k in start_f})
                local_solver.epoch_hook = hook
            if corr is not None:   # CP-10d 0046: None in round 0 and when no module has a direction
                local_solver.grad_hook = corr.client_hook(pt)
            collector, p0s = None, None
            if fcfg['fisher']:   # CP-10d 0052: Fisher factors of the last local epoch; F1 hook (None in round 0)
                collector = fz.FisherCollector({k: cm[k] for k in keys})
                last_ep = int(args.tau) - 1
                local_solver.epoch_begin_hook = (lambda m, e, c=collector, le=last_ep: c.activate() if e == le else None)
                if curv is not None and fisher_g:
                    p0s = {k: fh.product(init[k]) for k in init}
                    local_solver.grad_hook = curv.client_hook(pt, {k: v for k, v in p0s.items() if v is not None},
                                                              fisher_g)
                    bytes_fisher_down += sum((specs[k][0] + specs[k][1]) * 2 for k in fisher_g)
            _, loss, _ = local_solver.lora_tuning(model=model, ldr_train=loaders[i], args=args, client_index=len(deltas),
                                                  client_real_id=i, round=t, hete_group_id=g)
            local_solver.epoch_hook = None
            local_solver.grad_hook = None
            local_solver.epoch_begin_hook = None
            if drift is not None:
                drift.train_oracle(oracle_start, loaders[i], args, rng_start, o_ep)
                drift.add_client(i, g, range(l), n_true[i], c_ep, o_ep)
            fac = pt.full_factors()
            pt.remove()
            d = {}
            for k in keys:
                if k not in fac or fac[k][0].shape[0] == 0 or int(r_tot[k]) <= 0:
                    continue
                p = fh.product(fac[k])
                p0 = (p0s[k] if p0s is not None and k in p0s else fh.product(init[k])) if k in init else None
                d[k] = p - p0 if p0 is not None else p
                bytes_up += (specs[k][0] + specs[k][1]) * int(r_tot[k]) * 4
            last_upload[i] = {k: fac[k] for k in d}
            if collector is not None:
                fz_i = collector.factors()
                collector.remove()
                if fisher_const:
                    fz_i = {k: (torch.ones(specs[k][0], dtype=torch.float16), torch.ones(specs[k][1], dtype=torch.float16))
                            for k in keys}
                fz_i = {k: f for k, f in fz_i.items() if k in d}
                bytes_fisher_up += fz.upload_bytes(fz_i)
                fisher_up.append(fz_i)
            deltas.append((i, d, {k: int(r_main[k]) for k in keys}))
            weights.append(n_true[i])
            if loss:
                losses.append(float(loss))
            if cfg['aggregate_head']:
                msd = model.state_dict()
                head_updates.append((n_true[i], {k: msd[k].detach().cpu() - head_state[k] for k in head_keys
                                                 if 'modules_to_save' in k}))
            del model
            MEM_TRACK.client()
        times['train'] = time.time() - t2
        MEM_TRACK.end('train')

        # ------------------------------------------------------------------ server
        t3 = time.time()
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        contrib = {}
        if fcfg['fedhera_agg'] == 'fedhera' and fcfg['fedhera_fisheragg']:   # CP-10d 0052 F2
            for k in keys:
                rows = [(wi, d[k], f.get(k)) for wi, (_, d, _), f in zip(w, deltas, fisher_up) if k in d]
                if not rows:
                    continue
                fs, ws = [f for _, _, f in rows], [wi for wi, _, _ in rows]
                a = None if any(f is None for f in fs) else fz.alphas(fs, ws, fcfg['fedhera_fisheragg_eps'])
                if a is None:   # equal F_i (or a client without factors): FedHera's sum, in its order
                    for wi, v, _ in rows:
                        dense[k] = dense[k] + float(wi) * v
                else:
                    dense[k] = dense[k] + fz.merge(a, [v for _, v, _ in rows], ws).to(dense[k].dtype)
        elif fcfg['fedhera_agg'] == 'fedhera':
            fedhera_server_update(dense, deltas, w, fcfg['server_momentum'], fcfg['server_lr'], momentum_buf,
                                  renorm=fcfg['fedhera_agg_renorm'], exclude_tail=fcfg['fedhera_agg_exclude_tail'])
        else:
            if fcfg['fedhera_fisheragg']:   # CP-10d 0052 F2 + PRISM: the PRISM branch below runs on the rows alpha_i o Delta_i
                deltas = fisher_prism_rows(deltas, w, fisher_up, keys, fcfg['fedhera_fisheragg_eps'])
            for k in keys:
                rows = [(wi, d[k]) for wi, (_, d, rm) in zip(w, deltas) if k in d and rm[k] > 0]
                contrib[k] = len(rows)
                if not rows:
                    pstate[k].step(torch.zeros((0, 1), dtype=torch.float64), [], [], [], mode=cfg['prism_agg'], round_=t)
                    continue
                D = torch.stack([v.reshape(-1).double() for _, v in rows])
                om = np.asarray([wi for wi, _ in rows])
                upd = pstate[k].step(D, om, np.ones(len(rows)), np.zeros(len(rows), dtype=int), mode=cfg['prism_agg'],
                                     round_=t)
                if upd is not None:
                    dense[k] = dense[k] + upd.reshape(specs[k]).float()
        if head_updates:
            ntot = float(sum(n for n, _ in head_updates))
            for k in head_updates[0][1]:
                head_state[k] = head_state[k] + sum((n / ntot) * u[k] for n, u in head_updates)
        if fcfg['fisher'] and fcfg['fedhera_fcurv_mu'] > 0:   # CP-10d 0052: F_g for the next round's F1 term
            fisher_g = fz.global_factors(fisher_up, weights)
        if fcfg['fedhera_atw']:
            dn = float(torch.sqrt(sum((v.float() ** 2).sum() for v in dense.values())))
            for i, f in last_upload.items():
                atw_stats[i] = (fh.atw_score(f, dense, dn), t)
        times['aggregate'] = time.time() - t3
        d_row = None
        if corr is not None:   # CP-10d 0046: the applied update of this round is the next round's direction
            d_row = {'beta': corr.beta, 'bytes_down_extra': int(corr.bytes_down), 'modules_with_dir': len(corr.u)}
            corr.bytes_down = 0
            corr.end_round(dense_before, dense)
            d_row['mean_cos_prev_dir'] = (float(np.mean(list(corr.last_cos.values()))) if corr.last_cos else None)
        drift_row = None
        if drift is not None:
            eye = {k: torch.eye(specs[k][1], dtype=torch.float64) for k in keys}
            drift_row = drift.end_round(t, None, applied={k: LowRank((dense[k] - dense_before[k]).double(), eye[k])
                                                          for k in keys})

        # ------------------------------------------------------------------ evaluation (as every arm)
        free_between_phases()
        MEM_TRACK.begin('eval')
        t4 = time.time()
        net = global_net()
        net.eval()
        test_stats = val_stats = None
        if cfg['prism_eval_isolate_rng']:
            rng_cpu = torch.get_rng_state()
            rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        do_test = (cfg['prism_eval_schedule'] == 'every' or (t + 1) % int(cfg['prism_eval_test_every']) == 0
                   or t >= args.round - int(cfg['prism_eval_test_last']))
        test_acc = None
        test_extra = None
        if do_test and ext:   # primary metric of the dataset, logged as test_acc (CP-10d 0030)
            test_acc, test_extra = stage_c.evaluate(copy.deepcopy(net), dataset_test, args, t,
                                                    stats=bool(cfg['prism_eval_stats']))
        elif do_test and cfg['prism_eval_stats']:
            test_acc, test_stats = prism_eval(copy.deepcopy(net), dataset_test, args, t)
        elif do_test:
            test_acc, _ = on_copy(test_vit, net, dataset_test, args, t)
        val_acc = None
        if holdout_set is not None and ext:   # CP-10d 0052: the dataset's primary metric on the hold-out
            val_acc, _ = stage_c.evaluate(copy.deepcopy(net), holdout_set, args, t)
        elif holdout_set is not None:
            if cfg['prism_eval_stats']:
                val_acc, val_stats = prism_eval(copy.deepcopy(net), holdout_set, args, t)
            else:
                val_acc, _ = on_copy(test_vit, net, holdout_set, args, t)
        if cfg['prism_eval_isolate_rng']:
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state_all(rng_cuda)
        if test_acc is not None and test_acc > best_test_acc:
            best_test_acc = test_acc
            metric_keys['Accuracy'] = 1
        times['eval'] = time.time() - t4
        MEM_TRACK.end('eval')
        times['round'] = time.time() - t0
        train_loss = float(np.mean(losses)) if losses else float('nan')
        by_tier = {}
        for r in ranks:
            by_tier.setdefault(str(r['tier']), []).append(r)
        log.append('rounds.jsonl', {
            'mem': MEM_TRACK.take(),
            'round': t, 'selected': [int(i) for i in selected], 'lr': args.local_lr, 'train_loss': train_loss,
            'bytes_up': int(bytes_up), 'bytes_down': int(bytes_down), 'bytes_down_fedhera_accounting': float(bytes_down_theirs),
            'fedhera_agg': fcfg['fedhera_agg'], 'tiers': fcfg['fedhera_tiers'],
            'ranks_by_tier': {g: {'r_tot': float(np.mean([r['r_tot'] for r in rr])),
                                  'r_main': float(np.mean([r['r_main'] for r in rr])),
                                  'modules_trained': float(np.mean([r['modules_trained'] for r in rr]))}
                              for g, rr in sorted(by_tier.items())},
            'clients': ranks, 'atw_lambda_mean': float(np.mean(lambdas)) if lambdas else None,
            'dense_norm': float(torch.sqrt(sum((v.float() ** 2).sum() for v in dense.values()))),
            'update_norm': float(torch.sqrt(sum(((dense[k] - dense_before[k]).float() ** 2).sum() for k in keys))),
            'prism_contributors': contrib or None,
            'global_drift': None if drift_row is None else drift_row['global_drift'],
            'times_s': times, **({'fedhera_d': d_row} if d_row is not None else {}),
            **({'fisher': {'bytes_up': int(bytes_fisher_up), 'bytes_down': int(bytes_fisher_down),
                           'mb_up': bytes_fisher_up / 2 ** 20, 'mb_down': bytes_fisher_down / 2 ** 20,
                           'modules_global': len(fisher_g)}} if fcfg['fisher'] else {})})
        if drift_row is not None:
            log.append('drift.jsonl', drift_row)
        log.append('timeline.jsonl', {'event': 'round_end', 'round': t, 't': time.time(), 'eval_s': times['eval']})
        erow = {'round': t, 'test_acc': None if test_acc is None else float(test_acc),
                'best_test_acc': float(best_test_acc),
                'val_acc': None if val_acc is None else float(val_acc),
                'test_stats': test_stats, 'val_stats': val_stats}
        if ext:
            from utils.eval_ext import METRIC_NAME
            from utils.datasets_ext import task_kind
            erow.update({'metric': METRIC_NAME[task_kind(args)], 'dataset': args.dataset, 'test_extra': test_extra})
        log.append('eval.jsonl', erow)
        if args.accelerator.is_local_main_process:
            print(f"[FEDHERA] r={t} loss={train_loss:.4f} test={'-' if test_acc is None else f'{test_acc:.4f}'} "
                  f"val={'-' if val_acc is None else f'{val_acc:.4f}'} up={bytes_up / 2**20:.1f}MB "
                  f"down={bytes_down / 2**20:.1f}MB t={times['round']:.1f}s", flush=True)
        args.accelerator.wait_for_everyone()
    return (best_test_acc, 0.0, 0.0, 0.0), metric_keys
