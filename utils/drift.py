"""Client-drift metrics (CP-10d patch 0008 A). Logging only: nothing here changes training.

Enabled by the engine flag ``prism_drift`` (default off). For every selected client of a round:

  client   dW_c^e = s (B_e A_e - B_0 A_0) per LoRA module (query, value of every layer), after each local epoch e,
           where (B_0, A_0) is the global LoRA at the start of the round and s = lora_alpha / r.
  oracle   the same client, the same start (the current global model with its LoRA merged into the base weights),
           the same data order, dropout masks and number of steps (the torch RNG is reset to the client's starting
           state and restored afterwards), but a rank-``prism_drift_rank`` (64) LoRA on query and value of EVERY
           layer, alpha = rank (s = 1, as the client model), all LoRA factors and the head trainable, same optimiser
           and lr. dW_o^e = B64_e A64_e (B64 starts at 0).

Per client and epoch:  rel_drift_all     = ||dW_c - dW_o|| / ||dW_o||, all modules
                       rel_drift_trained = the same over the modules of the layers this client trained
                       cos_all           = cos(dW_c, dW_o), all modules
Per round:             dispersion[j]        mean pairwise (1 - cos) of the clients' dW_c of layer j (query and value
                                            together), over the clients that changed layer j (>= 2 needed)
                       oracle_dispersion[j] the same for the oracle updates (every client trains every layer)
                       global_drift         1 - cos and ||dW_g - dW_O|| / ||dW_O||, where dW_g is the update the
                                            server actually applied (after server_step / FedAvgM) and
                                            dW_O = sum_i w_i dW_o,i (w: the arm's `weighting`, uniform or samples)
                       agg_err              the same two numbers for dW_g against sum_i w_i dW_c,i (the error of the
                                            aggregation itself, product space vs what the server applied)

All inner products use the factors (<U1 V1, U2 V2> = sum((U1^T U2) * (V1 V2^T))); dense d x d matrices are formed
only for the two round aggregates. Factors of the chosen rounds (``prism_drift_save_rounds``) are saved per epoch
to <run_dir>/drift_dw/r<t>.pt in float16.
"""
import copy
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_KEY_RE = re.compile(r'layer\.(\d+)\.attention\.attention\.(query|value)\.lora_([AB])\.')


def lora_factors(sd) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]:
    """{(layer, module): (B, A)} as float64 CPU tensors from a PEFT state dict (any LoRA rank)."""
    tmp: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        m = _KEY_RE.search(k)
        if m:
            tmp.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v.detach().to('cpu', torch.float64)
    return {key: (d['B'], d['A']) for key, d in tmp.items() if 'A' in d and 'B' in d}


class LowRank(object):
    """dW = U @ V per module key; a dict of these is one update of the whole model."""
    __slots__ = ('U', 'V')

    def __init__(self, U, V):
        self.U, self.V = U, V


def delta(new, old, scaling) -> Dict[Tuple[int, str], LowRank]:
    """s (B_new A_new - B_old A_old) per key, as a rank-(r_new + r_old) product. old=None: s B_new A_new."""
    out = {}
    for key, (B, A) in new.items():
        if old is None:
            out[key] = LowRank(scaling * B, A)
        else:
            Bo, Ao = old[key]
            out[key] = LowRank(torch.cat([scaling * B, -scaling * Bo], 1), torch.cat([A, Ao], 0))
    return out


def inner(x: LowRank, y: LowRank) -> float:
    return float(((x.U.T @ y.U) * (x.V @ y.V.T)).sum())


def dense(x: LowRank) -> torch.Tensor:
    return x.U @ x.V


def _sum(f, keys):
    return float(sum(f(k) for k in keys))


def compare(c, o, keys) -> Tuple[Optional[float], Optional[float], float, float]:
    """(rel ||c - o|| / ||o||, cos(c, o), ||c||, ||o||) over the given keys."""
    cc = _sum(lambda k: inner(c[k], c[k]), keys)
    oo = _sum(lambda k: inner(o[k], o[k]), keys)
    co = _sum(lambda k: inner(c[k], o[k]), keys)
    rel = float(np.sqrt(max(cc + oo - 2 * co, 0.0) / oo)) if oo > 0 else None
    cos = co / float(np.sqrt(cc * oo)) if cc > 0 and oo > 0 else None
    return rel, cos, float(np.sqrt(max(cc, 0.0))), float(np.sqrt(max(oo, 0.0)))


def pairwise_dispersion(updates: List[Dict], keys) -> Optional[float]:
    """Mean pairwise (1 - cos) over the updates whose norm over `keys` is > 0; None with fewer than 2."""
    vs = [u for u in updates if _sum(lambda k: inner(u[k], u[k]), keys) > 0]
    if len(vs) < 2:
        return None
    n2 = [_sum(lambda k: inner(u[k], u[k]), keys) for u in vs]
    d = []
    for a in range(len(vs)):
        for b in range(a + 1, len(vs)):
            ab = _sum(lambda k: inner(vs[a][k], vs[b][k]), keys)
            d.append(1.0 - ab / np.sqrt(n2[a] * n2[b]))
    return float(np.mean(d))


def _dense_compare(g: Dict, ref: Dict, keys) -> Dict[str, Optional[float]]:
    gg = sum(float((g[k] * g[k]).sum()) for k in keys)
    rr = sum(float((ref[k] * ref[k]).sum()) for k in keys)
    gr = sum(float((g[k] * ref[k]).sum()) for k in keys)
    return {'one_minus_cos': (1.0 - gr / np.sqrt(gg * rr)) if gg > 0 and rr > 0 else None,
            'rel_err': float(np.sqrt(max(gg + rr - 2 * gr, 0.0) / rr)) if rr > 0 else None,
            'norm_applied': float(np.sqrt(gg)), 'norm_ref': float(np.sqrt(rr))}


class DriftTracker(object):
    """Collects the per-epoch client and oracle updates of one round and writes one drift.jsonl row."""

    def __init__(self, net_glob, rank=64, save_rounds=(), run_dir=None):
        pc = net_glob.peft_config['default']
        self.scaling = float(pc.lora_alpha) / float(pc.r)
        self.rank = int(rank)
        self.save_rounds = set(int(x) for x in (save_rounds or []))
        self.run_dir = run_dir
        self.reset()

    def reset(self):
        self.start = None
        self.clients: List[dict] = []

    # ---------------------------------------------------------------- RNG
    @staticmethod
    def rng_get():
        return torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    @staticmethod
    def rng_set(st):
        torch.set_rng_state(st[0])
        if st[1] is not None:
            torch.cuda.set_rng_state_all(st[1])

    # ---------------------------------------------------------------- per client
    def begin_round(self, global_model):
        self.reset()
        self.start = lora_factors(global_model)
        self.keys = sorted(self.start)
        self.layers = sorted(set(j for j, _ in self.keys))

    def client_hook(self, store: List):
        def hook(model, epoch):
            store.append(delta(lora_factors(model.state_dict()), self.start, self.scaling))
        return hook

    def oracle_hook(self, store: List):
        def hook(model, epoch):
            store.append(delta(lora_factors(model.state_dict()), None, 1.0))
        return hook

    def train_oracle(self, net_glob, ldr_train, args, rng_start, store: List):
        """Rank-`rank` LoRA on every layer from the merged current global model; the torch RNG is set to the
        client's starting state for the training and restored to its current state afterwards."""
        from accelerate import Accelerator, DistributedDataParallelKwargs
        from peft import LoraConfig, get_peft_model
        rng_after_client = self.rng_get()
        pc = net_glob.peft_config['default']
        base = copy.deepcopy(net_glob).merge_and_unload()
        oracle = get_peft_model(base, LoraConfig(r=self.rank, lora_alpha=self.rank,
                                                 target_modules=list(pc.target_modules),
                                                 lora_dropout=pc.lora_dropout, bias='none',
                                                 modules_to_save=list(pc.modules_to_save or [])))
        oracle.train()
        accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
        optimizer = torch.optim.AdamW([p for p in oracle.parameters() if p.requires_grad], lr=args.local_lr)
        oracle, optimizer, ldr = accelerator.prepare(oracle, optimizer, ldr_train)
        hook = self.oracle_hook(store)
        self.rng_set(rng_start)
        try:
            for epoch in range(args.tau):
                with accelerator.accumulate(oracle):
                    for batch in ldr:
                        optimizer.zero_grad()
                        loss = oracle(**batch).loss
                        accelerator.backward(loss)
                        optimizer.step()
                hook(accelerator.unwrap_model(oracle), epoch)
        finally:
            self.rng_set(rng_after_client)
        from utils.mem import release_accelerator, release_amp_wrapper   # CP-10d 0040
        release_amp_wrapper(oracle)
        release_accelerator(accelerator)
        del oracle, optimizer, base

    def add_client(self, client_id, tier, trained_layers, weight, c_epochs, o_epochs):
        trained = sorted(int(j) for j in trained_layers)
        tkeys = [k for k in self.keys if k[0] in set(trained)]
        rows = []
        for e, (c, o) in enumerate(zip(c_epochs, o_epochs)):
            rel_all, cos_all, nc, no = compare(c, o, self.keys)
            rel_tr, cos_tr, _, _ = compare(c, o, tkeys) if tkeys else (None, None, 0.0, 0.0)
            rows.append({'epoch': e, 'rel_drift_all': rel_all, 'rel_drift_trained': rel_tr, 'cos_all': cos_all,
                         'cos_trained': cos_tr, 'norm_client': nc, 'norm_oracle': no})
        self.clients.append({'client': int(client_id), 'tier': int(tier), 'trained_layers': trained,
                             'weight': float(weight), 'epochs': rows, '_c': c_epochs, '_o': o_epochs})

    # ---------------------------------------------------------------- per round
    def end_round(self, t, global_after, applied=None) -> dict:
        """applied: the round's applied update as {key: LowRank}; default (None) = the LoRA change of global_after
        since begin_round (every LoRA engine). Engines with another global state (FedHera, 0017) pass it."""
        if applied is None:
            applied = delta(lora_factors(global_after), self.start, self.scaling)
        w = np.array([c['weight'] for c in self.clients], dtype=np.float64)
        w = w / w.sum()
        last_c = [c['_c'][-1] for c in self.clients]
        last_o = [c['_o'][-1] for c in self.clients]
        g = {k: dense(applied[k]) for k in self.keys}
        O = {k: sum(float(wi) * dense(u[k]) for wi, u in zip(w, last_o)) for k in self.keys}
        Cm = {k: sum(float(wi) * dense(u[k]) for wi, u in zip(w, last_c)) for k in self.keys}
        row = {'round': int(t), 'rank_oracle': self.rank, 'scaling_client': self.scaling,
               'clients': [{k: v for k, v in c.items() if not k.startswith('_')} for c in self.clients],
               'dispersion': {}, 'oracle_dispersion': {}, 'global_drift_layer': {}}
        for j in self.layers:
            kj = [k for k in self.keys if k[0] == j]
            row['dispersion'][str(j)] = pairwise_dispersion(last_c, kj)
            row['oracle_dispersion'][str(j)] = pairwise_dispersion(last_o, kj)
            row['global_drift_layer'][str(j)] = _dense_compare(g, O, kj)
        row['global_drift'] = _dense_compare(g, O, self.keys)
        row['agg_err'] = _dense_compare(g, Cm, self.keys)
        for name in ('rel_drift_all', 'rel_drift_trained'):
            v = [c['epochs'][-1][name] for c in self.clients if c['epochs'] and c['epochs'][-1][name] is not None]
            row['mean_' + name] = float(np.mean(v)) if v else None
        d = [x for x in row['dispersion'].values() if x is not None]
        row['mean_dispersion'] = float(np.mean(d)) if d else None
        if t in self.save_rounds and self.run_dir:
            import os
            os.makedirs(os.path.join(self.run_dir, 'drift_dw'), exist_ok=True)

            def pack(ups):
                return [{f'{k[0]}.{k[1]}': (u[k].U.half(), u[k].V.half()) for k in self.keys} for u in ups]
            torch.save({'note': 'dW = U @ V per module, per local epoch; float16',
                        'clients': [{'client': c['client'], 'client_dW': pack(c['_c']), 'oracle_dW': pack(c['_o'])}
                                    for c in self.clients],
                        'applied': {f'{k[0]}.{k[1]}': (applied[k].U.half(), applied[k].V.half()) for k in self.keys}},
                       os.path.join(self.run_dir, 'drift_dw', f'r{t}.pt'))
        self.reset()
        return row
