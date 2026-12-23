"""FedHera-D: drift-corrected local steps on the FedHera client side (CP-10d 0046; docs/SWEEP_D.md).

The FedPRISM-D rule (utils/prism_d.py, mode mime) carried over to FedHera's prefix-gated factors. Off by default
(fedhera_d_beta 0): no hook is installed and the client loop is unchanged.

Server, end of round t-1: per module k, the dense update it applied, Delta_k = W_k(after) - W_k(before) (after
FedHera's sum or PRISM), and u_k = Delta_k / ||Delta_k||_F. Modules with Delta_k = 0 get no direction.

Client i in round t, module k with r_main_ik > 0: the trainable prefix is (A, B) = the first r_main rows of the pushed
A and columns of the pushed B, with LoRA scaling s (alpha / r_tot). The prefix's contribution is s B A, so a dense
direction u maps to the factor-space direction

    m_A = s B^T u   (r_main x d_in),    m_B = s u A^T   (d_out x r_main)

at the round's start point (A, B), i.e. the gradient the dense direction would induce on the factors. In gradient
form the server's descent direction is -m, normalised over the module, m_hat = m / ||(m_A, m_B)||. In every local step
the gradient g of the prefix of module k becomes

    d = (1 - beta) g - beta ||g|| m_hat          (||g|| over the module's prefix: A rows and B columns < r_main)

as FedPRISM-D: the server direction scaled to the current gradient's norm, so the mix does not depend on the fp16
loss scale. m_hat is fixed during the round. Round 0, beta = 0, modules with r_main = 0 and modules without a stored
direction are the plain client.

Communication: the client needs m_hat (or u's projection), r_main (d_in + d_out) floats per trained module; this is
counted as bytes_down_extra (4 bytes per float). Upload is unchanged. Memory: one prefix-sized tensor per trained
module; no extra forward or backward pass.

Status: heuristic, no convergence guarantee (as utils/prism_d.py).
"""
from typing import Dict, Optional

import torch


class FactorDirection(object):
    def __init__(self, beta: float):
        if not 0.0 <= float(beta) < 1.0:
            raise ValueError('fedhera_d_beta must be in [0, 1)')
        self.beta = float(beta)
        self.u: Dict[object, torch.Tensor] = {}
        self.bytes_down = 0
        self.last_cos: Dict[object, float] = {}

    # ------------------------------------------------------------------ server side
    def end_round(self, before: Dict[object, torch.Tensor], after: Dict[object, torch.Tensor]) -> None:
        """Store u_k from the applied update; self.last_cos[k] = cos(u_{t-1,k}, applied_{t,k}) (staleness)."""
        old, self.u, self.last_cos = self.u, {}, {}
        for k in after:
            d = after[k].detach().cpu().float() - before[k].detach().cpu().float()
            n = float(torch.linalg.norm(d))
            if n <= 0:
                continue
            if k in old:
                self.last_cos[k] = float((old[k] * d).sum()) / n
            self.u[k] = d / n

    def direction(self, k, A: torch.Tensor, B: torch.Tensor, scale: float) -> Optional[tuple]:
        """m_hat = (m_A, m_B) / norm for module k at prefix factors A (r x d_in), B (d_out x r); None if none."""
        if k not in self.u or A.shape[0] == 0:
            return None
        u = self.u[k]
        ma = scale * (B.t().float() @ u)
        mb = scale * (u @ A.t().float())
        n = float(torch.sqrt((ma ** 2).sum() + (mb ** 2).sum()))
        if n <= 0:
            return None
        return ma / n, mb / n

    # ------------------------------------------------------------------ client side
    def client_hook(self, pt):
        """hook(model, accelerator) editing the prefix gradients of the modules installed by `pt` (a
        utils.fedhera_port.PrefixTail), or None when nothing would change. Directions are computed from the prefix
        factors as installed (the round's start point)."""
        if self.beta <= 0 or not self.u:
            return None
        items = []
        for k, r in pt.records.items():
            rm = int(r['r_main'])
            if rm <= 0:
                continue
            m, ad = r['module'], r['adapter']
            wa, wb = m.lora_A[ad].weight, m.lora_B[ad].weight
            dirs = self.direction(k, wa.detach()[:rm].cpu(), wb.detach()[:, :rm].cpu(), float(r['scale']))
            if dirs is None:
                continue
            self.bytes_down += (dirs[0].numel() + dirs[1].numel()) * 4
            items.append((wa, wb, rm, dirs[0].to(wa.device), dirs[1].to(wb.device)))
        if not items:
            return None
        beta = self.beta

        def hook(model, accelerator=None):
            for wa, wb, rm, ma, mb in items:
                if wa.grad is None or wb.grad is None:
                    continue
                ga, gb = wa.grad[:rm].float(), wb.grad[:, :rm].float()
                gn = torch.sqrt((ga ** 2).sum() + (gb ** 2).sum())
                wa.grad[:rm].copy_(((1 - beta) * ga - beta * gn * ma.float()).to(wa.grad.dtype))
                wb.grad[:, :rm].copy_(((1 - beta) * gb - beta * gn * mb.float()).to(wb.grad.dtype))
        return hook
