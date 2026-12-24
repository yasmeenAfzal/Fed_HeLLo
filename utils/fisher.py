"""Factored diagonal Fisher of the LoRA-adapted dense weights, and the two FedHera candidates that use it
(CP-10d 0052; docs/SWEEP_D.md amendment 2026-12-24, candidates F1 and F2).

Fisher factors (client side, last local epoch only)
  For a LoRA-adapted Linear module k with input a (d_in) and output gradient g (d_out), the gradient of the dense
  weight is sum_t g_t a_t^T. Its diagonal Fisher is approximated by the factored (K-FAC diagonal) form
      F_k ~ outer(E[g^2], E[a^2])      (d_out x d_in, never formed on the client)
  stored as two fp32 vectors u_k = sum_t g_t^2 and v_k = sum_t a_t^2 over the tokens / patches of every batch of the
  LAST local epoch. They are accumulated in place on the module's device by a forward hook (a^2) and a tensor hook on
  the module output (g^2): no per-sample gradient, no extra forward or backward pass. Steps whose gradient is not
  finite (an fp16 overflow step that the scaler skips) are not accumulated.
  Normalisation: u_k / mean(u_k) and v_k / mean(v_k), so the factored F_k has mean 1 over the module. This removes the
  loss scale (fp16), the batch-mean factor and the number of steps, and makes mu (F1) comparable across modules and
  datasets. Upload: the two normalised vectors in fp16 (2 (d_in + d_out) bytes per module), counted as
  bytes_up_fisher; the server converts them back to fp32.

Global Fisher (server): F_g,k = outer(U_k, V_k) with U_k, V_k the n_i-weighted means of the uploaded normalised
  factors of module k (the clients that uploaded module k this round), normalised to mean 1 again. Sent down in fp16
  with the next round's push (bytes_down_fisher).

F1, fedhera_fcurv_mu > 0 (client): the local loss gains mu / 2 sum_k sum_{o,i} F_g,k[o,i] (Delta_k[o,i])^2 with
  Delta_k = s (B A) - P0_k the module's dense update so far in the round (exactly the upload FedHera computes, current
  product minus the pushed product). Its gradient is added to the trainable prefix's gradients after each backward,
  before the optimizer step (the same forward / backward; no second pass):
      G = mu F_g o Delta,   dA_prefix += s B_prefix^T G,   dB_prefix += s G A_prefix^T
  Round 0 (no F_g yet) and mu = 0 are the plain FedHera client (no hook installed).

F2, fedhera_fisheragg true (server): FedHera's sum Delta W += sum_i w_i Delta_i over the clients that uploaded module k
  becomes, per coordinate (o, i),
      Delta W += sum_i w_i alpha_i Delta_i,   alpha_i = (F_i + eps m) / (Fbar + eps m),
      Fbar = sum_i w_i F_i / sum_i w_i,  m = mean(Fbar),  eps = fedhera_fisheragg_eps (1e-3)
  so sum_i w_i alpha_i = sum_i w_i at every coordinate: the Fisher only redistributes FedHera's weight mass among the
  clients that trained the coordinate (rank masks and frozen tails enter through Delta_i exactly as in FedHera). With
  equal F_i (any constant) alpha_i = 1 and the rule is FedHera's sum; that case is taken by the plain sum, so it is
  bit-for-bit FedHera (tests/test_cp10d_0052.py). Computed per module as one stacked op on the stacked Delta_i.
  With fedhera_agg prism (F2 + PRISM shrinkage), the rows given to PRISM's per-module estimator are alpha_i o Delta_i,
  so PRISM's weighted mean is the F2 mean and its shrinkage acts on the Fisher-weighted rows; equal F_i: the rows are
  Delta_i (bit-for-bit fedhera_prismagg).
Status: heuristic; F is an approximation of the diagonal empirical Fisher, not the exact one.
"""
from typing import Dict, Optional, Tuple

import torch

EPS_DEFAULT = 1e-3


class FisherCollector(object):
    """Accumulates (u_k, v_k) for the given modules while active. Hooks are installed once per client model and
    removed by remove(); activate() is called at the start of the last local epoch."""

    def __init__(self, modules: Dict[object, torch.nn.Module]):
        self.u, self.v, self.handles, self.active = {}, {}, [], False
        for k, m in modules.items():
            self.handles.append(m.register_forward_hook(self._make_hook(k)))

    def _make_hook(self, k):
        def hook(mod, inputs, output):
            if not self.active or not torch.is_grad_enabled() or not output.requires_grad:
                return None
            x = inputs[0].detach()
            dims = tuple(range(x.dim() - 1))
            a2 = x.float().pow(2).sum(dims)

            def ghook(g, k=k, a2=a2, dims=dims):
                if not torch.isfinite(g).all():
                    return None
                g2 = g.detach().float().pow(2).sum(dims)
                if k in self.u:
                    self.u[k].add_(g2)
                    self.v[k].add_(a2)
                else:
                    self.u[k], self.v[k] = g2, a2.clone()
                return None
            output.register_hook(ghook)
            return None
        return hook

    def activate(self):
        self.active = True

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles, self.active = [], False

    def factors(self) -> Dict[object, Tuple[torch.Tensor, torch.Tensor]]:
        """{k: (u / mean u, v / mean v)} on the CPU in fp16 (the upload); modules with a zero factor are left out."""
        out = {}
        for k in self.u:
            u, v = normalise(self.u[k]), normalise(self.v[k])
            if u is None or v is None:
                continue
            out[k] = (u.half().cpu(), v.half().cpu())
        return out


def normalise(x: torch.Tensor) -> Optional[torch.Tensor]:
    m = float(x.mean())
    if not m > 0 or not torch.isfinite(x).all():
        return None
    return x / m


def upload_bytes(f: Dict[object, Tuple[torch.Tensor, torch.Tensor]]) -> int:
    return int(sum((u.numel() + v.numel()) * 2 for u, v in f.values()))


def global_factors(uploads, w) -> Dict[object, Tuple[torch.Tensor, torch.Tensor]]:
    """F_g per module from [(client factors dict)] and the matching weights w (n_i): weighted means of the fp32 factors
    of the clients that uploaded the module, normalised to mean 1, returned in fp16 (the download)."""
    acc = {}
    for wi, f in zip(w, uploads):
        for k, (u, v) in f.items():
            a = acc.setdefault(k, [0.0, torch.zeros_like(u, dtype=torch.float32), torch.zeros_like(v, dtype=torch.float32)])
            a[0] += float(wi)
            a[1].add_(u.float(), alpha=float(wi))
            a[2].add_(v.float(), alpha=float(wi))
    out = {}
    for k, (tot, u, v) in acc.items():
        u, v = normalise(u / tot), normalise(v / tot)
        if u is not None and v is not None:
            out[k] = (u.half(), v.half())
    return out


def _same(fs):
    u0, v0 = fs[0]
    return all(torch.equal(u, u0) and torch.equal(v, v0) for u, v in fs[1:])


def alphas(fs, w, eps: float = EPS_DEFAULT) -> Optional[torch.Tensor]:
    """alpha_i per coordinate, stacked [n, d_out, d_in] (fp32), from the clients' factors fs = [(u_i, v_i)] and their
    weights w; None when every F_i is equal (alpha_i = 1 exactly). One stacked op: F = U^T-weighted outer products."""
    if len(fs) <= 1 or _same(fs):
        return None
    U = torch.stack([u.float() for u, _ in fs])           # n x d_out
    V = torch.stack([v.float() for _, v in fs])           # n x d_in
    wt = torch.as_tensor([float(x) for x in w], dtype=torch.float32)
    F = U[:, :, None] * V[:, None, :]                     # n x d_out x d_in
    fbar = torch.einsum('n,noi->oi', wt, F) / wt.sum()
    em = eps * float(fbar.mean())
    return (F + em) / (fbar + em)


def fisher_merge(rows, w, fs, eps: float = EPS_DEFAULT) -> torch.Tensor:
    """sum_i w_i alpha_i Delta_i for one module (rows: the Delta_i, fs: their factors, w: FedHera's weights);
    equal factors: the plain sum sum_i w_i Delta_i in FedHera's order (bit-for-bit)."""
    a = alphas(fs, w, eps)
    if a is None:
        out = None
        for wi, d in zip(w, rows):
            out = float(wi) * d if out is None else out + float(wi) * d
        return out
    return merge(a, rows, w)


def merge(a: torch.Tensor, rows, w) -> torch.Tensor:
    """sum_i w_i a_i o Delta_i as one stacked op."""
    D = torch.stack([d.float() for d in rows])
    wt = torch.as_tensor([float(x) for x in w], dtype=torch.float32)
    return torch.einsum('n,noi,noi->oi', wt, a, D)


def fisher_rows(rows, w, fs, eps: float = EPS_DEFAULT):
    """The rows alpha_i o Delta_i given to PRISM (F2 + PRISM); equal factors: the rows unchanged."""
    a = alphas(fs, w, eps)
    if a is None:
        return list(rows)
    return [a[j] * rows[j].float() for j in range(len(rows))]


class Curvature(object):
    """F1 client hook: adds the gradient of mu / 2 sum F_g o Delta^2 to the trainable prefix of every module with
    r_main > 0 and a global Fisher. Built once per client from the PrefixTail records and the pushed products."""

    def __init__(self, mu: float):
        if not float(mu) >= 0:
            raise ValueError('fedhera_fcurv_mu must be >= 0')
        self.mu = float(mu)

    def client_hook(self, pt, init_products: Dict[object, torch.Tensor], fg: Dict[object, Tuple[torch.Tensor, torch.Tensor]]):
        if self.mu <= 0 or not fg:
            return None
        items = []
        for k, r in pt.records.items():
            rm = int(r['r_main'])
            if rm <= 0 or k not in fg or k not in init_products:
                continue
            m, ad = r['module'], r['adapter']
            wa, wb = m.lora_A[ad].weight, m.lora_B[ad].weight
            dev, s = wa.device, float(r['scale'])
            c = -init_products[k].to(dev, torch.float32)          # constant part of Delta: s Bt At - P0
            if r['tail'] is not None:
                ta, tb = r['tail']
                c = c + s * (tb.to(dev, torch.float32) @ ta.to(dev, torch.float32))
            u, v = fg[k]
            items.append((wa, wb, rm, s, c, u.to(dev, torch.float32), v.to(dev, torch.float32)))
        if not items:
            return None
        mu = self.mu

        def hook(model, accelerator=None):
            with torch.no_grad():
                for wa, wb, rm, s, c, u, v in items:
                    if wa.grad is None or wb.grad is None:
                        continue
                    a, b = wa[:rm].float(), wb[:, :rm].float()
                    g = torch.addmm(c, b, a, alpha=s)                 # Delta = s B A + c
                    g.mul_(u[:, None]).mul_(v[None, :]).mul_(mu)      # G = mu F o Delta, in place
                    wa.grad[:rm].add_((s * (b.t() @ g)).to(wa.grad.dtype))
                    wb.grad[:, :rm].add_((s * (g @ a.t())).to(wb.grad.dtype))
        return hook


def chain(*hooks):
    """One grad_hook calling the given hooks in order (None entries dropped); None if none is left."""
    hs = [h for h in hooks if h is not None]
    if not hs:
        return None
    if len(hs) == 1:
        return hs[0]

    def hook(model, accelerator=None):
        for h in hs:
            h(model, accelerator)
    return hook
