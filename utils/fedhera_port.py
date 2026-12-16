# Portions of this file are ported from FedHera (https://github.com/shock-xiaoke/FedHera), commit
# 13ea5c1aa3741b0021a7fe0bce5cfaea390df072, Copyright the FedHera authors, licensed under the Apache License,
# Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0):
#   allocate_r_tot_for_client, allocate_r_main_for_client  <- source-code/fed_utils/rank_allocator.py (verbatim logic)
#   svd_push, atw_lambda, atw_score, dense_update            <- source-code/fed_utils/model_aggregation.py: FedHera
#   tier_budget                                             <- source-code/main.py: calculate_dynamic_budgets
#   install_prefix_tail                                     <- source-code/fed_utils/adaptive_peft.py:
#                                                              install_lora_frozen_tail, load_weight_fedhera_if_exists
# Changes: file I/O replaced by in-memory state; the ViT/peft 0.4 adapter is handled per module (see
# docs/FEDHERA_PORT.md for every deviation). Everything else in this file is new (CP-10d 0017).
"""FedHera algorithm pieces for the ViT / CIFAR-100 port (CP-10d 0017). No global RNG is used anywhere."""
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

COMPUTE_MS_PER_PARAM = 1.7e-04       # their constant (model_aggregation.py, main.py)
BYTES_DOWN_MAIN = 2.0                # their quant_scheme main 'bfloat16' -> 2 bytes per element (byte accounting only)
VRAM_MB = 64000.0                    # their budget (never binding)
ATW_BETA = 0.9                       # their decay base


# ------------------------------------------------------------------------------- rank_allocator.py (verbatim)
def allocate_r_tot_for_client(layers, B_down_bytes, bytes_per_col):
    r_tot = {L: 0 for L in layers}
    cost_used = 0
    layer_energy = {}
    for L, meta in layers.items():
        sigma = meta.get("sigma", np.array([]))
        layer_energy[L] = sigma.astype(float) ** 2
    while True:
        best_gain = -1.0
        best_L = None
        found_candidate = False
        for L, energy_array in layer_energy.items():
            r = r_tot[L]
            if r >= len(energy_array):
                continue
            cost_increase = bytes_per_col.get(L, 1.0)
            if cost_used + cost_increase > B_down_bytes:
                continue
            current_energy = energy_array[r]
            gain = current_energy / max(cost_increase, 1e-9)
            if gain > best_gain:
                best_gain = gain
                best_L = L
                found_candidate = True
        if not found_candidate:
            break
        r_tot[best_L] += 1
        cost_used += bytes_per_col.get(best_L, 1.0)
    return r_tot, cost_used


def allocate_r_main_for_client(layers, r_tot, M_bytes, T_ms, c_mem_per_col, c_time_per_col, alpha=None, beta=None):
    r_main = {L: 0 for L in layers}
    M_left, T_left = float(M_bytes), float(T_ms)
    layer_energy_map = {}
    for L, meta in layers.items():
        sigma = meta.get("sigma", np.array([]))
        layer_energy_map[L] = sigma.astype(float) ** 2
    while True:
        current_T_ratio = max(T_left, 1e-9) / max(T_ms, 1e-9)
        current_M_ratio = max(M_left, 1e-9) / max(M_bytes, 1e-9)
        invT = 1.0 / current_T_ratio
        invM = 1.0 / current_M_ratio
        sum_inv = invT + invM
        a = (invT / sum_inv) if alpha is None else alpha
        b = (invM / sum_inv) if beta is None else beta
        best = None
        for L, sigma_sq in layer_energy_map.items():
            r = r_main[L]
            limit = min(r_tot.get(L, 0), len(sigma_sq))
            if r >= limit:
                continue
            cost_t = c_time_per_col.get(L, 1.0)
            cost_m = c_mem_per_col.get(L, 1.0)
            if (M_left < cost_m) or (T_left < cost_t):
                continue
            unit_cost = a * cost_t + b * cost_m
            gain = sigma_sq[r] / max(unit_cost, 1e-12)
            if (best is None) or (gain > best[0]):
                best = (gain, L, cost_m, cost_t)
        if best is None:
            break
        _, Lbest, cost_m, cost_t = best
        r_main[Lbest] += 1
        M_left -= cost_m
        T_left -= cost_t
    return r_main, (M_bytes - M_left), (T_ms - T_left)


# ------------------------------------------------------------------------------- budgets (main.py)
TIERS = {   # (r_main, r_tot) as all-module rank equivalents
    'native': {0: (4, 32), 1: (8, 48), 2: (16, 64)},          # their Low / Medium / High (M2)
}
NATIVE_MAIN_RATIO = {0: 4 / 32, 1: 8 / 48, 2: 16 / 64}        # their r_main / r_tot per tier: 1/8, 1/6, 1/4


def tier_targets(mode: str, layers_by_tier: Dict[int, int], lora_r: int, n_layers: int) -> Dict[int, Tuple[float, float]]:
    """(r_main, r_tot) all-module rank equivalents per tier. 'native': their published tiers (M2). 'matched' (M1):
    r_tot = our per-tier upload (layers_g x 2 modules x lora_r columns) spread over all 2 n_layers modules, i.e.
    layers_g lora_r / n_layers (main 6/9/12 layers at r 16: 8 / 12 / 16; budget_3_6_12: 4 / 8 / 16), and r_main =
    r_tot x their native ratio of that tier."""
    if mode == 'native':
        return dict(TIERS['native'])
    if mode != 'matched':
        raise ValueError("fedhera_tiers must be 'matched' or 'native'")
    out = {}
    for g, lg in layers_by_tier.items():
        rt = float(lg) * float(lora_r) / float(n_layers)
        out[g] = (rt * NATIVE_MAIN_RATIO[min(g, 2)], rt)
    return out


def tier_budget(specs: Dict[str, Tuple[int, int]], r_main_eq: int, r_tot_eq: int, safety: float):
    """Their calculate_dynamic_budgets for one tier: B_down (bytes) and step budget (ms) for the given all-module rank
    targets, times `safety` (theirs 1.1). specs: {module: (d_out, d_in)}."""
    unit = sum(d_out + d_in for d_out, d_in in specs.values())
    return {'B_down_bytes': unit * BYTES_DOWN_MAIN * r_tot_eq * safety,
            'step_ms': unit * COMPUTE_MS_PER_PARAM * r_main_eq * safety,
            'M_bytes': VRAM_MB * 1024 * 1024}


def allocate(usv: Dict[str, dict], specs, budget) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Water-filling r_tot then r_main for one client, as in FedHera() (ablation None, not coupled)."""
    layers = {k: {'sigma': usv[k]['sigma']} for k in usv}
    bpc = {k: int((specs[k][0] + specs[k][1]) * BYTES_DOWN_MAIN) for k in usv}
    cmem = {k: int((specs[k][0] + specs[k][1]) * 2.0 * 3.5) for k in usv}
    ctime = {k: float((specs[k][0] + specs[k][1]) * COMPUTE_MS_PER_PARAM) for k in usv}
    r_tot, _ = allocate_r_tot_for_client(layers, int(budget['B_down_bytes']), bpc)
    r_main, _, _ = allocate_r_main_for_client(layers, r_tot, int(budget['M_bytes']), float(budget['step_ms']),
                                              cmem, ctime)
    return r_tot, r_main


# ------------------------------------------------------------------------------- server (model_aggregation.py)
def svd_all(dense: Dict[str, torch.Tensor]) -> Dict[str, dict]:
    out = {}
    for k, w in dense.items():
        u, s, vh = torch.linalg.svd(w.float(), full_matrices=False)
        out[k] = {'U': u, 'S': s, 'Vh': vh, 'sigma': s.numpy()}
    return out


def svd_push(usv: dict, rt: int, lora_alpha: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Their push package for one module: B = U sqrt(S rt/alpha), A = sqrt(S rt/alpha) Vh (first rt components),
    so that (alpha / rt) B A = U_rt S_rt Vh_rt."""
    s = usv['S'][:rt] * (float(rt) / float(max(lora_alpha, 1e-12)))
    root = torch.sqrt(s)
    return root.unsqueeze(1) * usv['Vh'][:rt, :], usv['U'][:, :rt] * root.unsqueeze(0)   # A [rt, d_in], B [d_out, rt]


def atw_lambda(stat, epoch: int, temperature: float = 2.0) -> float:
    """ATW lambda for the push built after round `epoch` (their code: current_round = epoch + 1)."""
    s, t_hat = stat if stat is not None else (0.0, -1)
    decay = ATW_BETA ** (epoch - t_hat)
    lam = 1.0 - math.exp(-1.0 * (1.0 + s * decay) * (epoch + 1) / temperature)
    return max(0.0, min(1.0, lam))


def atw_score(factors: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], dense: Dict[str, torch.Tensor],
              dense_norm: float) -> float:
    """s_i = cos(client's latest full product, dense update) from factors (A, B, scale), as their trace form."""
    dot, sq = 0.0, 0.0
    for k, (a, b, sc) in factors.items():
        if k not in dense:
            continue
        g = dense[k].float()
        dot += float(torch.sum(a.float() * (b.float().T @ g))) * sc
        sq += float(torch.sum((b.float().T @ b.float()) * (a.float() @ a.float().T))) * sc * sc
    cn = math.sqrt(max(sq, 0.0))
    return dot / (dense_norm * cn) if dense_norm > 1e-6 and cn > 1e-6 else 0.0


# ------------------------------------------------------------------------------- client adapter (adaptive_peft.py)
# Keyword arguments of LoraLayer.update_layer after (adapter_name, r, lora_alpha, lora_dropout, init_lora_weights),
# with the values that keep a plain LoRA layer, as peft's own defaults (LoraConfig: use_rslora False, use_dora False).
# peft 0.4.0 has none of them; peft 0.10.0 requires use_rslora (positional, no default) and has use_dora=False.
_UPDATE_LAYER_EXTRA = {'use_rslora': False, 'use_dora': False}


def update_layer_compat(module, adapter, r, lora_alpha, dropout):
    """module.update_layer(adapter, r, lora_alpha, dropout, init_lora_weights=False) on the installed peft (0.4.0 on
    the sandbox, 0.10.0 on Aoraki). Extra parameters get peft's plain-LoRA defaults; an unknown REQUIRED parameter
    raises instead of guessing (CP-10d 0025)."""
    import inspect
    params = [p for p in inspect.signature(module.update_layer).parameters.values() if p.name != 'self']
    kw = {}
    for p in params[5:]:   # after adapter_name, r, lora_alpha, lora_dropout, init_lora_weights
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.name in _UPDATE_LAYER_EXTRA:
            kw[p.name] = _UPDATE_LAYER_EXTRA[p.name]
        elif p.default is p.empty:
            raise TypeError(f'peft LoraLayer.update_layer has an unknown required parameter {p.name!r}: '
                            f'signature {inspect.signature(module.update_layer)}')
    module.update_layer(adapter, r, lora_alpha, dropout, False, **kw)


class PrefixTail(object):
    """Installs FedHera's per-module adapter on a peft 0.4 LoRA Linear: trainable prefix of rank r_main (rank 1 of
    zeros when r_main = 0, as theirs), frozen tail (r_main..r_tot) added by a forward hook, both with scaling
    alpha / r_tot and the module's LoRA dropout. Modules with r_tot = 0 get a rank-1 zero adapter and no tail
    (their code would keep the previous client's weights there; see docs/FEDHERA_PORT.md)."""

    def __init__(self):
        self.handles, self.records = [], {}

    def install(self, module, key, A, B, r_main, r_tot, lora_alpha, dropout, adapter='default'):
        prefix = max(1, r_main)
        # peft's update_layer builds new nn.Linear modules, which draw from the global torch CPU RNG; restore it so
        # the data-order and dropout streams match every other arm (the drawn weights are overwritten below).
        rng = torch.get_rng_state()
        update_layer_compat(module, adapter, prefix, lora_alpha, dropout)
        torch.set_rng_state(rng)
        wa, wb = module.lora_A[adapter].weight, module.lora_B[adapter].weight
        with torch.no_grad():
            wa.zero_()
            wb.zero_()
            if r_main > 0:
                wa[:r_main].copy_(A[:r_main].to(wa.dtype))
                wb[:, :r_main].copy_(B[:, :r_main].to(wb.dtype))
        scale = float(lora_alpha) / float(max(r_tot, 1))
        module.scaling[adapter] = scale
        tail = None
        if r_tot > r_main:
            tail = (A[r_main:r_tot].detach().clone(), B[:, r_main:r_tot].detach().clone())
            drop = module.lora_dropout[adapter]

            def hook(mod, inputs, output, tail=tail, scale=scale, drop=drop):
                x = inputs[0]
                ta, tb = tail[0].to(x.device, x.dtype), tail[1].to(x.device, x.dtype)
                return output + (F.linear(F.linear(drop(x), ta), tb) * scale).to(output.dtype)
            self.handles.append(module.register_forward_hook(hook))
        self.records[key] = {'module': module, 'r_main': r_main, 'r_tot': r_tot, 'scale': scale, 'tail': tail,
                             'adapter': adapter}

    def full_factors(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]:
        """Their get_lora_state_with_frozen_tails: (A_full, B_full, scale) per module (prefix + tail)."""
        out = {}
        for k, r in self.records.items():
            m, ad = r['module'], r['adapter']
            a = m.lora_A[ad].weight.detach().cpu().float()[:r['r_main']].clone()
            b = m.lora_B[ad].weight.detach().cpu().float()[:, :r['r_main']].clone()
            if r['tail'] is not None:
                a = torch.cat([a, r['tail'][0].cpu().float()], 0)
                b = torch.cat([b, r['tail'][1].cpu().float()], 1)
            out[k] = (a, b, r['scale'])
        return out

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def default_lora_init(d_out: int, d_in: int, r: int, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """peft's default LoRA init (A ~ kaiming_uniform(a=sqrt(5)) = U(-1/sqrt(d_in), 1/sqrt(d_in)), B = 0) drawn
    from a private generator, so round 0 does not consume the global RNG."""
    bound = 1.0 / math.sqrt(d_in)
    a = (torch.rand(r, d_in, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * bound
    return a, torch.zeros(d_out, r)


def product(f: Tuple[torch.Tensor, torch.Tensor, float]) -> torch.Tensor:
    a, b, sc = f
    return (b @ a) * sc if a.numel() and b.numel() else None
