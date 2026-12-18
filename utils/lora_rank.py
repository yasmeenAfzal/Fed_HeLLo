"""LoRA rank option for the FedPRISM engine (CP-10d 0028, Stage B1b, docs/PRISM_R.md).

utils/model_utils.model_setup (original Fed-HeLLo code, never modified) hard-codes LoraConfig(r=16, lora_alpha=16).
model_setup_rank builds the SAME model (ViT branch: same checkpoint, labels, target modules query/value, dropout 0.1,
bias none, classifier saved) with LoRA rank r and alpha, and leaves the global torch RNG exactly where model_setup
would have left it, so a rank-r run draws the same data order, client schedule and dropout streams as the r = 16 run
of the same seed (paired). Only the initial LoRA A factors differ (they have a different shape).

Alpha: the B1b arms keep alpha / r = 16 / 16 = 1, i.e. alpha = r (32 / 64), so the LoRA scaling factor alpha / r is
the same as in every r = 16 arm.

With r = 16 and alpha = 16 the result is identical to model_setup (state dict and RNG; tests/test_prism_r.py).
"""
import copy

import torch


def _lora_config(r, alpha):
    from peft import LoraConfig
    return LoraConfig(r=r, lora_alpha=alpha, target_modules=["query", "value"], lora_dropout=0.1, bias="none",
                      modules_to_save=["classifier"])


def model_setup_rank(args, r, alpha):
    """As model_setup(args) for 'google/vit-base-patch16-224-in21k', with LoRA rank r and lora_alpha alpha.
    Returns (args, net_glob, global_model, dim) like model_setup."""
    from peft import get_peft_model
    from transformers import AutoModelForImageClassification
    from utils.model_utils import model_dim
    if args.model != 'google/vit-base-patch16-224-in21k':
        raise NotImplementedError('prism_lora_r is implemented for the ViT path only')
    model = AutoModelForImageClassification.from_pretrained(
        args.model, label2id=args.label2id, id2label=args.id2label, ignore_mismatched_sizes=True)
    rng_base = torch.get_rng_state()
    # where model_setup (r = 16) leaves the RNG: run its peft step on a copy and keep only the RNG state
    ref = get_peft_model(copy.deepcopy(model), _lora_config(16, 16))
    rng_r16 = torch.get_rng_state()
    del ref
    torch.set_rng_state(rng_base)
    net_glob = get_peft_model(model, _lora_config(int(r), alpha))
    torch.set_rng_state(rng_r16)
    net_glob.to(args.device)
    global_model = copy.deepcopy(net_glob.state_dict())
    return args, net_glob, global_model, model_dim(global_model)


def lora_bytes_per_layer(r, d_in=768, d_out=768, modules=2, bytes_per=4):
    """Bytes of one layer's LoRA factors (A: r x d_in, B: d_out x r) for query and value, fp32."""
    return modules * (d_in + d_out) * int(r) * bytes_per


def fedprism_bytes(layers_by_tier, r, n_layers=12):
    """Analytic per-client bytes of a FedPRISM / Fed-HeLLo-family client at rank r: up = its k layers, down = the
    global LoRA of all n_layers layers. {tier: (up, down)}."""
    per = lora_bytes_per_layer(r)
    return {g: (k * per, n_layers * per) for g, k in layers_by_tier.items()}


def fedhera_bytes(r_tot_eq, n_modules=24, d=768):
    """Analytic per-client bytes of a FedHera client with all-module rank-equivalent r_tot (up = down: r_tot SVD
    components per module, fp32)."""
    return n_modules * (d + d) * r_tot_eq * 4
