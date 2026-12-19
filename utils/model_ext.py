"""Stage C model setup (CP-10d 0030, docs/STAGE_C.md). ViT-base and BERT-base go to the ORIGINAL
utils.model_utils.model_setup (never modified). The two instruction models are not in the public Fed-HeLLo code;
they follow the authors' later public code (TNI-playground/FedFM, Fed-pilot/utils/model_utils.py, commit 8e503fa):
AutoModelForCausalLM + LoRA r 8, alpha 16 on q_proj / v_proj, task CAUSAL_LM, with ONE documented change: dropout 0.1
as the paper (section V-A: "scaling parameter and dropout probability are set to 16 and 0.1") instead of 0.05 in that
code. The layer count of the model must equal lora_layer (checked here, so a config cannot silently allocate over the
wrong number of layers)."""
import copy

from utils.datasets_ext import LLM_MODELS

LLM_LORA = dict(r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'], lora_dropout=0.1, bias='none',
                task_type='CAUSAL_LM')


def n_layers(model):
    cfg = model.config
    for k in ('num_hidden_layers', 'n_layer', 'num_layers'):
        if getattr(cfg, k, None):
            return int(getattr(cfg, k))
    raise ValueError('cannot read the layer count of the model')


BERT_LORA = dict(r=16, lora_alpha=16, target_modules=['query', 'value'], lora_dropout=0.1, bias='none')   # original


def _peft_paired(model, default_kw, kw):
    """get_peft_model with LoraConfig(**kw), leaving the torch RNG where LoraConfig(**default_kw) would leave it (as
    utils/lora_rank.model_setup_rank does for ViT), so a rank-r run stays paired with the default-rank run."""
    import torch
    from peft import LoraConfig, get_peft_model
    if kw == default_kw:
        return get_peft_model(model, LoraConfig(**kw))
    rng_base = torch.get_rng_state()
    ref = get_peft_model(copy.deepcopy(model), LoraConfig(**default_kw))
    rng_default = torch.get_rng_state()
    del ref
    torch.set_rng_state(rng_base)
    net = get_peft_model(model, LoraConfig(**kw))
    torch.set_rng_state(rng_default)
    return net


def model_setup_ext(args, lora_r=None, lora_alpha=None):
    """(args, net_glob, global_model, dim), as model_setup. lora_r / lora_alpha: the prism_lora_r option (CP-10d 0028);
    alpha default: r for ViT / BERT (alpha / r = 16 / 16) and 2 r for the LLMs (alpha / r = 16 / 8)."""
    from utils.model_utils import model_dim
    if args.model == 'google/vit-base-patch16-224-in21k':
        if lora_r is None:
            from utils.model_utils import model_setup
            out = model_setup(args)
        else:
            from utils.lora_rank import model_setup_rank
            out = model_setup_rank(args, int(lora_r), int(lora_alpha if lora_alpha is not None else lora_r))
        _check_layers(args, out[1])
        return out
    if args.model == 'bert-base-uncased':
        if lora_r is None:
            from utils.model_utils import model_setup
            out = model_setup(args)
            _check_layers(args, out[1])
            return out
        from transformers import AutoModelForSequenceClassification
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=args.num_classes)
        kw = dict(BERT_LORA, r=int(lora_r), lora_alpha=int(lora_alpha if lora_alpha is not None else lora_r))
        net_glob = _peft_paired(model, BERT_LORA, kw)
    elif args.model in LLM_MODELS:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.model)
        kw = dict(LLM_LORA)
        if lora_r is not None:
            kw['r'] = int(lora_r)
            kw['lora_alpha'] = int(lora_alpha if lora_alpha is not None else 2 * int(lora_r))
        net_glob = _peft_paired(model, LLM_LORA, kw)
    else:
        raise NotImplementedError(f'model {args.model!r} is not set up (docs/STAGE_C.md)')
    net_glob.to(args.device)
    _check_layers(args, net_glob)
    global_model = copy.deepcopy(net_glob.state_dict())
    return args, net_glob, global_model, model_dim(global_model)


def _check_layers(args, net):
    base = net.get_base_model() if hasattr(net, 'get_base_model') else net
    n = n_layers(base)
    if int(args.lora_layer) != n:
        raise ValueError(f'{args.model} has {n} transformer layers but the config sets lora_layer {args.lora_layer}')
