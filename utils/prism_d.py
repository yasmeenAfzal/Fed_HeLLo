"""FedPRISM-D: client-side drift correction (CP-10d 0016; docs/PRISM.md "FedPRISM-D", docs/FEDPRISM_D.md).

Two modes, both off by default (prism_d_mode none). Neither touches a random generator.

mime (FedPRISM-D, download only)
    Mime-Lite-style local step with the server's per-layer estimated update as the fixed direction of the round.
    After round t-1 the server keeps, per LoRA layer l, the update it actually applied, Delta_l (the output of the
    chosen estimator S2 / S2b, after server_step / FedAvgM), and sends u_l = Delta_l / ||Delta_l|| to the clients
    of round t that train layer l (one LoRA-sized vector per trained layer, download only). In every local step,
    for each trained layer l (all its LoRA tensors concatenated), the gradient g_l is replaced by

        d_l = (1 - beta) g_l - beta ||g_l|| u_l

    i.e. the server direction (a descent direction, so -u_l in gradient form) scaled to the norm of the current
    gradient. Matching the norm makes the mix independent of the gradient scale, so it is unchanged under the fp16
    loss scaling of accelerate and needs no conversion between update and gradient units. beta = 0, round 0 and
    layers with no stored update are exactly the plain client.

scaffold (ablation, SCAFFOLD with HT-weighted server control)
    Per client i and trained layer l a control c_il (kept between participations, zero at first), a server control
    c_l. Local step: g - c_il + c_l (multiplied by the loss scale when fp16 scaling is active). After training,
    option II: c_il+ = c_il - c_l + (x_t - y_i) / (K_i lr). Server: c_l <- c_l + (1/N) sum_{i in C_l} (1/pi_il)
    (c_il+ - c_il), N = number of clients (Horvitz-Thompson for layer inclusion). Upload: update + control delta.
    Caveat (stated, not corrected): option II assumes SGD steps; with AdamW (x_t - y_i)/(K lr) is in units of
    Adam steps, not gradients.

Status: heuristic. No convergence guarantee is claimed (Mime and SCAFFOLD analyses assume full-parameter SGD with
unbiased, full-precision statistics; none of that holds here).
"""
import re
from typing import Dict, Optional

import torch

MODES = ('none', 'mime', 'scaffold')


def layer_of(key: str) -> Optional[int]:
    """LoRA layer index of a parameter / state-dict key ('...layer.<j>....lora_...'), else None."""
    if 'lora' not in key:
        return None
    m = re.search(r'\.layer\.(\d+)\.', key)
    if m:
        return int(m.group(1))
    m = re.findall(r'\d+', key)
    return int(m[0]) if m else None


def _strip(name: str) -> str:
    return name[len('module.'):] if name.startswith('module.') else name


class ClientCorrection(object):
    def __init__(self, mode: str = 'none', beta: float = 0.0, num_users: int = 1):
        if mode not in MODES:
            raise ValueError(f'prism_d_mode must be one of {MODES}, got {mode}')
        if mode == 'mime' and not (0.0 <= beta <= 1.0):
            raise ValueError('prism_d_beta must be in [0, 1]')
        self.mode, self.beta, self.N = mode, float(beta), int(num_users)
        self.u: Dict[int, Dict[str, torch.Tensor]] = {}       # mime: unit server direction per layer
        self.c: Dict[str, torch.Tensor] = {}                  # scaffold: server control per key
        self.ci: Dict[int, Dict[str, torch.Tensor]] = {}      # scaffold: client controls
        self.bytes_down = 0
        self.last_cos: Dict[int, float] = {}

    @property
    def active(self) -> bool:
        return self.mode == 'scaffold' or (self.mode == 'mime' and self.beta > 0)

    # ------------------------------------------------------------------ client side
    def grad_hook(self, client: int, trained: set):
        """Returns hook(model, accelerator) that edits .grad of the LoRA parameters of the trained layers in place
        (called after backward, before optimizer.step), or None when nothing would change."""
        if not self.active:
            return None
        if self.mode == 'mime':
            dirs = {j: self.u[j] for j in trained if j in self.u}
            self.bytes_down += sum(v.numel() * 4 for j in dirs for v in dirs[j].values())
            if not dirs:
                return None
            beta = self.beta

            def hook(model, accelerator=None):
                groups = {}
                for n, p in model.named_parameters():
                    k = _strip(n)
                    j = layer_of(k)
                    if j in dirs and k in dirs[j] and p.grad is not None:
                        groups.setdefault(j, []).append((k, p))
                for j, ps in groups.items():
                    gn = torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for _, p in ps))
                    for k, p in ps:
                        m = dirs[j][k].to(p.grad.device, torch.float32)
                        p.grad.copy_(((1 - beta) * p.grad.float() - beta * gn * m).to(p.grad.dtype))
            return hook
        ci = self.ci.setdefault(client, {})
        keys = [k for k in self.c if layer_of(k) in trained]
        self.bytes_down += sum(self.c[k].numel() * 4 for k in keys)

        def hook(model, accelerator=None):
            scaler = getattr(accelerator, 'scaler', None)
            s = float(scaler.get_scale()) if scaler is not None else 1.0   # grads carry the fp16 loss scale
            for n, p in model.named_parameters():
                k = _strip(n)
                if k in self.c and layer_of(k) in trained and p.grad is not None:
                    corr = self.c[k] - ci.get(k, torch.zeros_like(self.c[k]))
                    p.grad.add_((s * corr).to(p.grad.device, p.grad.dtype))
        return hook

    # ------------------------------------------------------------------ server side
    def end_round(self, before: Dict[str, torch.Tensor], after: Dict[str, torch.Tensor]) -> dict:
        """mime: store u_l from the applied LoRA update after - before (per layer). Returns per-layer norms and, in
        self.last_cos, cos(u_{t-1,l}, applied_{t,l}) per layer (the staleness of the direction the clients used)."""
        self.last_cos = {}
        if self.mode != 'mime':
            return {}
        by = {}
        for k, v in after.items():
            j = layer_of(k)
            if j is not None and k in before:
                by.setdefault(j, {})[k] = (v.detach().cpu().float() - before[k].detach().cpu().float())
        norms = {}
        old_u, self.u = self.u, {}
        for j, d in by.items():
            nrm = float(torch.sqrt(sum((x ** 2).sum() for x in d.values())))
            norms[j] = nrm
            if j in old_u and nrm > 0:
                self.last_cos[j] = float(sum((old_u[j][k] * d[k]).sum() for k in d if k in old_u[j])) / nrm
            if nrm > 0:
                self.u[j] = {k: x / nrm for k, x in d.items()}
        return norms

    def scaffold_client_end(self, client: int, update: Dict[str, torch.Tensor], steps: int, lr: float) -> Dict:
        """Option II control update of one client for the keys it uploaded; returns {key: c_i+ - c_i}."""
        ci = self.ci.setdefault(client, {})
        out = {}
        for k, delta in update.items():
            c = self.c.setdefault(k, torch.zeros_like(delta, dtype=torch.float32))
            old = ci.get(k, torch.zeros_like(c))
            new = old - c + (-delta.float()) / (steps * lr)
            out[k] = new - old
            ci[k] = new
        return out

    def scaffold_server(self, deltas, pis) -> None:
        """deltas: list over contributing clients of {key: c_i+ - c_i}; pis: matching list of {layer: pi_il}."""
        acc = {}
        for d, pi in zip(deltas, pis):
            for k, v in d.items():
                acc[k] = acc.get(k, 0) + v / float(pi[layer_of(k)])
        for k, v in acc.items():
            self.c[k] = self.c[k] + v / self.N
