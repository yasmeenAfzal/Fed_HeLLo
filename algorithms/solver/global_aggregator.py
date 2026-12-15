import torch
import random
import numpy as np
import copy
from utils.model_utils import model_clip
from collections import defaultdict

def average(args, global_model, local_updates):
    '''
    simple average
    '''
    model_update = {k: local_updates[0][k] *0.0 for k in local_updates[0].keys()}
    for i in range(len(local_updates)):
        model_update = {k: model_update[k] +  local_updates[i][k] for k in global_model.keys()}

    global_model = {k: global_model[k] +  model_update[k]/ len(local_updates) for k in global_model.keys()}

    return global_model

def average_lora(args, global_model, local_updates):
    '''
    simple average
    '''
    model_update = {k: local_updates[0][k] *0.0 for k in local_updates[0].keys()}
    for i in range(len(local_updates)):
        if args.peft == 'lora':
            model_update = {k: model_update[k] +  local_updates[i][k] for k in global_model.keys() if 'lora' in k}
        else:
            model_update = {k: model_update[k] +  local_updates[i][k] for k in global_model.keys()}
    if args.peft == 'lora':
        for k in global_model.keys():
            if 'lora' in k:
                global_model[k] = global_model[k].detach().cpu() +  model_update[k]/ len(local_updates)
    else:
        global_model = {k: global_model[k].detach().cpu() +  model_update[k]/ len(local_updates) for k in global_model.keys()}

    return global_model

def average_lora_depthfl(args, global_model, loc_updates):
    '''
    hetero average
    '''
    model_update_avg_dict = {}

    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    for k in global_model.keys():
        if k in model_update_avg_dict:
            global_model[k] = global_model[k].detach().cpu() +  sum(model_update_avg_dict[k]) / len(model_update_avg_dict[k])

    return global_model

def weighted_average_lora_depthfl(args, global_model, loc_updates, num_samples):
    '''
    weighted hetero average
    '''
    model_update_avg_dict = {}
    model_weights_cnt = {}
    model_weights_list = {}

    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k: # classifier is not included
            for client_i, loc_update in enumerate(loc_updates):
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                        model_weights_cnt[k] += num_samples[client_i]
                        model_weights_list[k].append(num_samples[client_i])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])
                        model_weights_cnt[k] = 0.0
                        model_weights_cnt[k] += num_samples[client_i]
                        model_weights_list[k] = []
                        model_weights_list[k].append(num_samples[client_i])

    for k in global_model.keys():
        if k in model_update_avg_dict:
            weight_based = model_weights_cnt[k]
            model_weights_list[k] = [item/weight_based for item in model_weights_list[k]]
            global_model[k] = global_model[k].detach().cpu() + sum([model*weight for model, weight in zip(model_update_avg_dict[k], model_weights_list[k])])

    return global_model

    '''
    hetero average
    '''
    update_weights = []
    for updates in loc_updates:
        svd_weights = []
        keys = list(updates.keys())
        for i in range(0, len(keys), 2):
            keyA = keys[i]
            keyB = keys[i+1]
            tensorA = updates[keyA]
            tensorB = updates[keyB]
            tensorSVD = torch.matmul(tensorB, tensorA)
            svd_weights.append(tensorSVD)
        svd_weights = torch.stack(svd_weights)
        frobenius_norm = np.linalg.norm(tensorSVD, 'fro')
        update_weights.append(frobenius_norm)
    update_weights = update_weights / np.sum(update_weights)
    args.logger.info(update_weights, main_process_only=True)
    for index, (u, w) in enumerate(zip(loc_updates, update_weights)):
        loc_updates[index] = {key: value * w for key, value in u.items()}

    model_update_avg_dict = {}
    for k in global_model.keys():
        if 'lora' in k or 'classifier' in k:
            for loc_update in loc_updates:
                if k in loc_update:
                    if k in model_update_avg_dict:
                        model_update_avg_dict[k].append(loc_update[k])
                    else:
                        model_update_avg_dict[k] = []
                        model_update_avg_dict[k].append(loc_update[k])

    for k in global_model.keys():
        if k in model_update_avg_dict:
            if 'lora_A' in k:
                for i in range(global_model[k].size(0)):
                    temp = []
                    for tensor in model_update_avg_dict[k]:
                        if i < tensor.size(0):
                            temp.append(tensor[i, :])
                    if temp:
                        # global_model[k][i, :] = global_model[k][i, :].detach().cpu() + torch.stack(temp).mean(dim=0)
                        global_model[k][i, :] = global_model[k][i, :].detach().cpu() + torch.stack(temp).sum(dim=0)
            elif 'lora_B' in k:
                for i in range(global_model[k].size(1)):
                    temp = []
                    for tensor in model_update_avg_dict[k]:
                        if i < tensor.size(1):
                            temp.append(tensor[:, i])
                    if temp:
                        # global_model[k][:, i] = global_model[k][:, i].detach().cpu() + torch.stack(temp).mean(dim=0)
                        global_model[k][:, i] = global_model[k][:, i].detach().cpu() + torch.stack(temp).sum(dim=0)
    return global_model


    if args.privc == 'dp_randk' or args.privc == 'dp_topk' or args.privc == 'randk' or args.privc == 'topk':
        # error compensate, clipping, privately compress and average
        # lr_g = args.global_lr * 1/(t+1)**0.5
        pris_local_updates =[]
        norm_para=torch.zeros(args.num_users).to(args.device)
        for i in idxs_users:
            if (t+1) == args.tau:
                local_models[i] = {k:local_models[i][k] - global_model[k] for k in global_model.keys()}
                local_models[i], norm_para[i] = model_clip(local_models[i], args.clip)
            else:
                local_models[i] = {k:local_models[i][k] - global_model[k] + errors[i][k] for k in global_model.keys()}
                local_models[i], norm_para[i] = model_clip(local_models[i], args.clip)
                            
            pris_update = private_com(local_models[i], args)
            pris_local_updates.append(pris_update)
        print('weight norm', sum(norm_para)/len(idxs_users))
        
        global_update = {k: global_model[k] *0.0 for k in global_model.keys()}
        for i in len(idxs_users):
            global_update = {k: global_update[k] +  pris_local_updates[i][k] for k in global_update.keys()}
        
        global_update = {k: global_update[k] +  pris_local_updates[i][k] for k in global_update.keys()}
        global_model = {k: global_model[k] + global_update[k] for k in global_model.keys()}
    else:
        exit('Error: unrecognized private compressor for pefed.') 
        # global_model = aggregation_avg(local_models, idxs_users)
    return global_model

# ================================================================================================
# FedPRISM (CP-6): LoRA-aware debiased aggregation. New code only; nothing above is changed.
# Spec revision 11, §1.3-§1.5 D/E. Used only when the FedPRISM engine calls it.
# ================================================================================================
import re as _re
from utils.prism import MODES as _PRISM_MODES, PrismLayerState as _PrismLayerState, ScoreEMA as _ScoreEMA

PRISM_LAYER_RE = _re.compile(r'\.layers?\.(\d+)\.')


def prism_layer_of(key):
    """Layer index of a LoRA key (CP-6 item 1), or None for keys without one (e.g. the classifier).
    Raises if the name carries more than one layer pattern."""
    hits = PRISM_LAYER_RE.findall(key)
    if len(hits) > 1:
        raise ValueError(f'ambiguous layer index in {key}')
    return int(hits[0]) if hits else None


def prism_build_layer_map(keys):
    """(layer -> ordered LoRA keys, plain keys) for every trainable adapter key (CP-6 item 1).
    LoRA keys ('lora_A' / 'lora_B', any '.default.' adapter) must map to exactly one layer; keys of
    `modules_to_save` copies are 'plain' (FedAvg with pi = 1, CP-6 item 2)."""
    layers, plain = {}, []
    for k in keys:
        if 'modules_to_save' in k:
            plain.append(k)
            continue
        if 'lora_A' in k or 'lora_B' in k or 'lora_embedding' in k:
            j = prism_layer_of(k)
            if j is None:
                raise ValueError(f'LoRA key without a layer index: {k}')
            layers.setdefault(j, []).append(k)
    return {j: layers[j] for j in sorted(layers)}, plain


class PrismServerState(object):
    """All server-side FedPRISM state: the layer map, one PrismLayerState per layer and the score EMA."""

    def __init__(self, global_model, mode='adaptive', kalman=True, weighting='uniform', beta=0.9,
                 beta_agg=0.9, kmin=0.2, trust=2.0, rho=0.05, sigma_mode='per_tier', coast=False,
                 contributor_rule='uploaded', stage2=None, ess_guard=False):
        if mode not in _PRISM_MODES:
            raise ValueError(f'prism mode must be one of {_PRISM_MODES}')
        if contributor_rule not in ('uploaded', 'nonzero'):
            raise ValueError(contributor_rule)
        self.contributor_rule = contributor_rule
        if weighting not in ('uniform', 'samples'):
            raise ValueError(weighting)
        self.layer_keys, self.plain_keys = prism_build_layer_map(global_model.keys())
        self.layers = sorted(self.layer_keys)
        if self.layers != list(range(len(self.layers))):
            raise ValueError(f'LoRA layers must be 0..l-1, found {self.layers}')
        self.mode, self.kalman, self.weighting, self.stage2 = mode, kalman, weighting, stage2
        self.states = {j: _PrismLayerState(beta_agg=beta_agg, kmin=kmin, trust=trust, rho=rho,
                                           sigma_mode=sigma_mode, kalman=kalman, coast=coast, stage2=stage2,
                                           ess_guard=ess_guard)
                       for j in self.layers}
        self.scores = _ScoreEMA(len(self.layers), beta=beta)
        self.prev_A = {}   # diagnostics only (CP-10c e): last measured A per layer, split by factor


def _prism_factor_diag(state, j, keys, global_model, upd):
    """Diagnostics only (CP-10c e): per LoRA factor group of layer j, norms and cosines of the measured update
    A (= z), the filter state x and the applied update. Reads tensors; changes nothing."""
    st = state.states[j]
    A, x = st.diag_A, st.diag_x
    if A is None:
        return None
    slices, off = {'lora_A': [], 'lora_B': []}, 0
    for k in keys:
        n = global_model[k].numel()
        slices['lora_A' if 'lora_A' in k else 'lora_B'].append((off, off + n))
        off += n

    def take(v, sl):
        return torch.cat([v[a:b] for a, b in sl]) if v is not None else None

    def cos(a, b):
        if a is None or b is None:
            return None
        na, nb = float(a.norm()), float(b.norm())
        return float(a @ b) / (na * nb) if na > 0 and nb > 0 else None

    def ratio(a, b):
        return float(a.norm()) / float(b.norm()) if a is not None and b is not None and float(b.norm()) > 0 else None

    out = {}
    prev = state.prev_A.get(j, {})
    for g, sl in slices.items():
        if not sl:
            continue
        a, xg = take(A, sl), take(x, sl)
        ap = take(upd.double(), sl) if upd is not None else None
        out[g] = {'A_norm': float(a.norm()), 'applied_over_A': ratio(ap, a), 'x_over_z': ratio(xg, a),
                  'cos_A_prev': cos(a, prev.get(g)), 'cos_applied_A': cos(ap, a)}
        prev[g] = a.clone()
    state.prev_A[j] = prev
    return out


def _prism_omega(weighting, n):
    n = np.asarray(n, dtype=np.float64)
    if weighting == 'uniform':
        return np.full(n.shape[0], 1.0 / n.shape[0])
    return n / n.sum()


def prism_average_lora(args, global_model, loc_updates, client_meta, state, round_=None):
    """FedPRISM aggregation of LoRA deltas, per layer (spec §1.3-§1.5 D/E, CP-6).

    loc_updates : list over the clients of S_t of {key: delta} (CPU), as built by the existing engines
                  (only keys of layers the client trained are present).
    client_meta : list, same order, of dicts with
                  'n'     true local sample count n_i (len(dict_users[i]), §1.1),
                  'pi'    inclusion probabilities pi_ij over the l layers (array-like),
                  'tier'  tier / group id,
                  'lr'    local learning rate of this round,
                  'steps' number of local optimiser steps K_i.
    state       : PrismServerState (updated in place).
    Contributors (m_ij), set by state.contributor_rule:
      'uploaded' (default): every key of layer j is uploaded, exactly as average_lora_depthfl counts them.
          With fix flags off, a layer frozen by the substring bug (CP-0 4.7) is uploaded with an exactly-zero
          delta and counted, as in the baselines; so FedPRISM never gets a fix the baselines do not (§0.6).
      'nonzero': additionally the layer delta is not exactly zero (diagnostic; equals 'uploaded' whenever
          --fix_freeze_match is on).
    diag[j]['zero_delta_contributors'] counts uploaded all-zero layer deltas in either rule.
    Returns (global_model, diagnostics {layer: dict}).
    """
    if getattr(args, 'rank_list', None):
        raise NotImplementedError('rank-component masks (CP-6 item 3) are not implemented in this step')
    s = len(loc_updates)
    if len(client_meta) != s:
        raise ValueError('client_meta must have one entry per update')
    dump = _prism_dump_begin(global_model, loc_updates, client_meta, state, round_)   # validation V3, off by default
    omega_all = _prism_omega(state.weighting, [m['n'] for m in client_meta])
    pi_all = np.stack([np.asarray(m['pi'], dtype=np.float64) for m in client_meta]) if s else np.zeros((0, 0))
    tiers_all = np.asarray([m['tier'] for m in client_meta])
    diag = {}
    for j in state.layers:
        keys = state.layer_keys[j]
        rows, idx, n_zero = [], [], 0
        for i, upd in enumerate(loc_updates):
            present = [k in upd for k in keys]
            if not any(present):
                continue
            if not all(present):
                raise ValueError(f'client {i} uploaded only part of layer {j}')
            vec = torch.cat([upd[k].detach().to('cpu', torch.float64).reshape(-1) for k in keys])
            if not bool(torch.isfinite(vec).all()):
                raise ValueError(f'non-finite delta from client {i}, layer {j}')
            if bool((vec == 0).all()):
                n_zero += 1
                if state.contributor_rule == 'nonzero':
                    continue
            rows.append(vec)
            idx.append(i)
        C = len(idx)
        if C:
            D = torch.stack(rows)
            state.scores.update(j, D.norm(dim=1).numpy(), [client_meta[i]['lr'] for i in idx],
                                [client_meta[i]['steps'] for i in idx])
            pis = pi_all[idx, j]
            if np.any(pis <= 0):
                raise ValueError(f'layer {j}: a contributor has pi = 0')
            upd = state.states[j].step(D, omega_all[idx], pis, tiers_all[idx], mode=state.mode, round_=round_)
        else:
            upd = state.states[j].step(torch.zeros((0, 1), dtype=torch.float64), [], [], [],
                                       mode=state.mode, round_=round_)
        d = dict(state.states[j].last)
        d['factors'] = _prism_factor_diag(state, j, keys, global_model, upd)
        d['contributors'] = [int(i) for i in idx]
        d['zero_delta_contributors'] = n_zero
        diag[j] = d
        if upd is None:
            continue
        uniform_eq3 = (state.mode == 'eq3' and not state.kalman and state.weighting == 'uniform'
                       and getattr(state, 'stage2', None) is None)
        off = 0
        for k in keys:
            g = global_model[k]
            n = g.numel()
            if uniform_eq3:
                # bit-for-bit the arithmetic of average_lora_depthfl (CP-6 test): global + sum / count
                global_model[k] = g.detach().cpu() + sum(loc_updates[i][k] for i in idx) / len(idx)
            else:
                global_model[k] = g.detach().cpu() + upd[off:off + n].reshape(g.shape).to(g.dtype)
            off += n
    # modules_to_save copies (classifier): plain FedAvg over the uploaders, pi = 1 (CP-6 item 2)
    for k in state.plain_keys:
        up = [i for i, u in enumerate(loc_updates) if k in u]
        if not up:
            continue
        if state.weighting == 'uniform':
            global_model[k] = global_model[k].detach().cpu() + sum(loc_updates[i][k] for i in up) / len(up)
        else:
            w = _prism_omega('samples', [client_meta[i]['n'] for i in up])
            global_model[k] = global_model[k].detach().cpu() + sum(float(wi) * loc_updates[i][k] for wi, i in zip(w, up))
    _prism_dump_end(dump, global_model, state, diag)
    return global_model, diag


# ---------------------------------------------------------------------------- validation dumps (CP-10d 0022, V3)
def _prism_layer_state_dict(st):
    return {'sigma2': st.sigma2, 'sigma2_tier': st.sigma2_tier, 'b': st.b,
            'x': None if st.x is None else st.x.detach().cpu().numpy().copy(), 'P': st.P, 'Q': st.Q,
            'Q_raw': st.Q_raw, 'init': bool(st.kf_init), 'cos_hist': list(st.cos_hist),
            'prev_z': None if st.prev_z is None else st.prev_z.detach().cpu().numpy().copy()}


def _prism_dump_begin(global_model, loc_updates, client_meta, state, round_):
    """Copies of the inputs of one server step, when FEDPRISM_DUMP_DIR is set and the round is listed in
    FEDPRISM_DUMP_ROUNDS (comma-separated; default 0,1,2,3,4). Reads tensors only: no RNG, no state change."""
    import os
    out = os.environ.get('FEDPRISM_DUMP_DIR')
    rounds = [int(x) for x in os.environ.get('FEDPRISM_DUMP_ROUNDS', '0,1,2,3,4').split(',') if x.strip()]
    if not out or round_ is None or int(round_) not in rounds:
        return None
    st0 = next(iter(state.states.values()))
    return {'dir': out, 'round': int(round_),
            'global_before': {k: v.detach().cpu().double().numpy().copy() for k, v in global_model.items()},
            'uploads': [{k: v.detach().cpu().double().numpy().copy() for k, v in u.items()} for u in loc_updates],
            'pi': [np.asarray(m['pi'], dtype=np.float64).copy() for m in client_meta],
            'n': [int(m['n']) for m in client_meta], 'tiers': [int(m['tier']) for m in client_meta],
            'layer_keys': {j: list(ks) for j, ks in state.layer_keys.items()}, 'head_keys': list(state.plain_keys),
            'states_before': {j: _prism_layer_state_dict(st) for j, st in state.states.items()},
            'cfg': {'weighting': state.weighting, 'mode': state.mode, 'kalman': state.kalman, 'stage2': state.stage2,
                    'beta_agg': st0.beta_agg, 'kmin': st0.kmin, 'trust': st0.trust, 'rho': st0.rho,
                    'per_tier': st0.sigma_mode == 'per_tier', 'window': st0.s2_window, 'min_n': st0.s2_min_n,
                    'alpha': st0.s2_alpha, 'contributor_rule': state.contributor_rule}}


def _prism_dump_end(dump, global_model, state, diag):
    if dump is None:
        return
    import os
    os.makedirs(dump['dir'], exist_ok=True)
    dump['global_after'] = {k: v.detach().cpu().double().numpy().copy() for k, v in global_model.items()}
    dump['states_after'] = {j: _prism_layer_state_dict(st) for j, st in state.states.items()}
    dump['gate'] = {j: d.get('s2_gate') for j, d in diag.items()}
    dump['lam'] = {j: d.get('lam') for j, d in diag.items()}
    torch.save(dump, os.path.join(dump['dir'], f"server_round{dump['round']:03d}.pt"))
