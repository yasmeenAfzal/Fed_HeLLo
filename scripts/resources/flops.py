"""Analytic training cost of ViT-base + LoRA (query, value) local training, as the CP-10 arms run it (CP-10d 0026,
docs/RESOURCES.md). Pure arithmetic: no torch, no logs.

Counted: multiply-accumulates (MACs) of every matrix product (linear layers, attention QK^T and PV, LoRA factors,
patch embedding, classifier). FLOPs = 2 x MACs. Not counted: layer norms, softmax, GELU, dropout, residual adds,
the optimizer step (per step, not per sample; <= 10 x the trainable parameters) and evaluation.

Model (google/vit-base-patch16-224-in21k): d = 768, 12 layers, ff = 3072, patch 16 at 224 x 224, T = 197 tokens,
classifier on the CLS token (100 classes). LoRA on query and value of every layer (24 modules, 768 x 768 each).

Backward pass: input gradients are propagated from the top down to the LOWEST layer that holds any parameter with
requires_grad (nothing below it); weight gradients are computed for every LoRA factor that requires grad. In this
code base the Fed-HeLLo family (original LocalUpdate and LocalUpdateExactFreeze) puts excluded layers in an AdamW group
with lr = 0 but keeps requires_grad = True, so the lowest such layer is always layer 0 and all 24 modules get weight
gradients ("as implemented"). "True freezing" (requires_grad = False outside the trained set) is the hypothetical
reading of a k-layer budget: cheapest when the k layers are the top k, dearest when the set contains layer 0.
"""
from dataclasses import dataclass

D, LAYERS, FF, PATCH, IMG, CLASSES, LORA_R = 768, 12, 3072, 16, 224, 100, 16
T = (IMG // PATCH) ** 2 + 1          # 197
N_MODULES = 2 * LAYERS               # query + value per layer
MODULE_IO = D + D                    # d_in + d_out of every LoRA module (768 + 768)
HEAD_PARAMS = D * CLASSES + CLASSES  # 76,900
LORA_PARAMS_PER_LAYER = 2 * MODULE_IO * LORA_R   # 49,152 at r 16
BYTES_PER_LAYER_R16 = LORA_PARAMS_PER_LAYER * 4  # 196,608 bytes fp32 (A and B of query and value)


@dataclass
class Shape:
    d: int = D
    layers: int = LAYERS
    ff: int = FF
    t: int = T
    classes: int = CLASSES
    patch_in: int = 3 * PATCH * PATCH
    n_patches: int = T - 1


VIT_B = Shape()


def layer_linear_macs(s=VIT_B):
    """q, k, v, attention output (4 d x d) and the MLP (d x ff twice), per sample."""
    return 4 * s.t * s.d * s.d + 2 * s.t * s.d * s.ff


def layer_attn_macs(s=VIT_B):
    """QK^T and PV, per sample (all heads together)."""
    return 2 * s.t * s.t * s.d


def lora_macs(rank, s=VIT_B):
    """One LoRA module y = B A x of total rank `rank` on a d x d projection: T r (d_in + d_out)."""
    return s.t * rank * (s.d + s.d)


def forward_base_macs(s=VIT_B):
    """ViT forward without LoRA, per sample (patch embedding + encoder + classifier)."""
    return s.n_patches * s.patch_in * s.d + s.layers * (layer_linear_macs(s) + layer_attn_macs(s)) + s.d * s.classes


def train_macs_per_sample(ranks, grad_modules, s=VIT_B, head_trained=True):
    """MACs of one forward + backward of one sample.
    ranks: per LoRA module (index 2 j = query of layer j, 2 j + 1 = value), the total rank used in the forward
           (FedHera: trainable prefix + frozen tail).
    grad_modules: {module index: trainable rank} for the modules whose LoRA factors require grad (their weight
           gradients are computed at that rank). The lowest layer holding such a module sets how far down the input
           gradients go."""
    assert len(ranks) == 2 * s.layers
    fwd = forward_base_macs(s) + sum(lora_macs(r, s) for r in ranks)
    bwd = 0
    if head_trained:
        bwd += s.d * s.classes                       # classifier weight gradient (CLS token)
    if grad_modules:
        bwd += s.d * s.classes                       # gradient into the CLS feature
        low = min(m // 2 for m in grad_modules)
        for j in range(low, s.layers):
            r_layer = ranks[2 * j] + ranks[2 * j + 1]
            if j > low:   # full input gradient through the layer
                bwd += layer_linear_macs(s) + 2 * layer_attn_macs(s) + s.t * r_layer * (s.d + s.d)
            else:         # lowest layer: no gradient to its input (q, k, v input gradients and LoRA A input skipped)
                bwd += layer_linear_macs(s) - 3 * s.t * s.d * s.d       # output projection + MLP
                bwd += 3 * s.t * s.t * s.d                                # grad of P, of V (PV) and of Q (QK^T)
                bwd += s.t * r_layer * s.d                                # through B to the A output
        bwd += sum(lora_macs(r, s) for r in grad_modules.values())       # weight gradients of A and B
    return fwd + bwd


def fedhello_ranks(r=LORA_R, s=VIT_B):
    return [r] * (2 * s.layers)


def fedhello_family(k, mode, r=LORA_R, s=VIT_B):
    """Per-sample training MACs of a client with a k-layer budget.
    mode 'implemented': this code base (lr = 0 groups keep requires_grad: all 24 modules get gradients);
         'true_top': true freezing, the k trained layers are the top k (minimum);
         'true_with0': true freezing, the k layers include layer 0 (maximum)."""
    ranks = fedhello_ranks(r, s)
    if mode == 'implemented':
        layers = range(s.layers)
    elif mode == 'true_top':
        layers = range(s.layers - k, s.layers)
    elif mode == 'true_with0':
        layers = [0] + list(range(s.layers - k + 1, s.layers)) if k > 0 else []
    else:
        raise ValueError(mode)
    grads = {2 * j + q: r for j in layers for q in (0, 1)}
    return train_macs_per_sample(ranks, grads, s)


def fedhera_client(r_main_sum, r_tot_sum, modules_trained, s=VIT_B):
    """Per-sample training MACs of one FedHera client from its logged all-module sums (rounds.jsonl 'clients'):
    every module has a trainable prefix of rank max(1, r_main) (rank-1 zeros where r_main = 0) and a frozen tail of
    rank r_tot - r_main. Every module requires grad, so the backward reaches layer 0. Sums suffice because every
    module has the same shape."""
    n = 2 * s.layers
    prefix = r_main_sum + (n - int(modules_trained))
    tail = r_tot_sum - r_main_sum
    fwd_rank = prefix + tail
    # spread evenly over the modules (exact in total because lora_macs is linear in the rank)
    ranks = [fwd_rank / n] * n
    grads = {m: prefix / n for m in range(n)}
    return train_macs_per_sample(ranks, grads, s)


def fedhera_tier_uniform(r_main_eq, r_tot_eq, s=VIT_B):
    """Per-sample MACs for a tier's all-module rank targets (r_main_eq, r_tot_eq) spread uniformly."""
    n = 2 * s.layers
    rm = r_main_eq * n
    return fedhera_client(rm, r_tot_eq * n, n if r_main_eq >= 1 else int(round(rm)), s)


def flops(macs):
    return 2 * macs


if __name__ == '__main__':
    print(f'ViT-B/16 forward without LoRA: {forward_base_macs() / 1e9:.3f} GMACs per sample')
    for k in (3, 6, 9, 12):
        print(f'k={k:2d}  implemented {flops(fedhello_family(k, "implemented")) / 1e9:7.2f}  '
              f'true_top {flops(fedhello_family(k, "true_top")) / 1e9:7.2f}  '
              f'true_with0 {flops(fedhello_family(k, "true_with0")) / 1e9:7.2f}  GFLOPs per training sample')
