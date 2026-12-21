"""Stage C evaluation (CP-10d 0030, docs/STAGE_C.md): one call per dataset returning (primary metric, extras).

  image (CIFAR-100, DomainNet-121): top-1 accuracy, test.test_vit (original) or utils/prism_eval (same accuracy +
        prediction statistics);
  LEDGAR: macro-F1 (primary) and micro-F1, test.test_ledgar (original);
  Natural Instructions, Dolly-15k: ROUGE-L F-measure.
    primary  'rougeL_gen': greedy decoding (do_sample False, num_beams 1), at most GEN_MAX_NEW_TOKENS new tokens, from
             the Alpaca prompt without the response; reference = the response; mean over the test set.
    extra    'rougeL_tf': the authors' metric (Fed-pilot test_natural_instruction / test_dolly15k): teacher-forced
             argmax of the logits over the full prompt + response sequence, decoded and scored against the decoded
             labels (padding mapped to the pad token; theirs maps it to token id 1829), averaged per batch. Reported for comparison with the paper's numbers; not an endpoint.
ROUGE-L is computed here (rouge_l), as rouge_score does with its defaults (no stemmer): lowercase, every run of
non-alphanumeric characters is a separator, LCS-based precision / recall / F1 per pair; tests check it against
hand-computed values (and against rouge_score itself where that package is installed).
"""
import re

import numpy as np
import torch

GEN_MAX_NEW_TOKENS = 128   # fixed a priori (docs/STAGE_C.md); Dolly / NI responses are short, longer ones are cut
GEN_BATCH = 16             # default generation batch (stage_c_gen_batch); greedy decoding does not depend on it
                           # except through padding, which is on the left (the authors' tokenizer setting)


def _tokens(s):
    return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).split()


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(prediction, reference):
    """ROUGE-L F-measure of one pair (rouge_score defaults: no stemming)."""
    p, r = _tokens(prediction), _tokens(reference)
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def rouge_l_mean(preds, refs):
    return float(np.mean([rouge_l(p, r) for p, r in zip(preds, refs)])) if preds else 0.0


def eos_ids_of(model):
    e = getattr(getattr(model, 'generation_config', None), 'eos_token_id', None)
    if e is None:
        e = getattr(model.config, 'eos_token_id', None)
    return [] if e is None else ([int(e)] if isinstance(e, int) else [int(x) for x in e])


def _all_emitted(gen, eos):
    """True when every row of gen (generated tokens) contains one of the eos ids. Only comparison and max / min
    reductions (precompiled kernels; no jiterator)."""
    if gen.shape[1] == 0 or not eos:
        return False
    hit = torch.zeros(gen.shape[0], dtype=torch.uint8, device=gen.device)
    for e in eos:
        hit = torch.maximum(hit, (gen == e).to(torch.uint8).amax(dim=1))
    return bool(hit.amin().item() == 1)


def cut_at_eos(rows, eos):
    """Each row (list of token ids) up to, not including, its first eos id."""
    out = []
    for r in rows:
        k = next((j for j, x in enumerate(r) if x in eos), len(r))
        out.append(r[:k])
    return out


def greedy_generate(model, enc, pad_token_id, max_new_tokens=GEN_MAX_NEW_TOKENS):
    """Greedy decoding with transformers' own generate(), the same tokens as generate(...) with the model's eos, but
    without the eos bookkeeping of transformers 4.31's greedy_search, whose integer prod
    (`next_tokens.tile(..).ne(eos).prod(dim=0)`) is a jiterator kernel that torch 2.0.1+cu118 cannot compile for the
    RTX PRO 6000 (sm_120: "nvrtc: invalid value for --gpu-architecture"). CP-10d 0040.
    How: the call gets a generation config equal to the one generate() would use (built from the model config when
    the model's is, as generate() does) with eos_token_id None, passed explicitly (so generate() does not rebuild it)
    and also set as model.generation_config for the call (greedy_search falls back to it), restored after. A stopping
    criterion ends the batch once every row has emitted an eos id (only ==, max and min reductions), and each row is
    cut at its first eos. Stock generate() pads a finished row while others continue; here it keeps generating, but
    greedy rows are independent (attention mask), so no row's tokens before its eos change.
    Returns the generated token ids per row (lists), from the first eos on removed."""
    import copy as _copy
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
    eos = eos_ids_of(model)
    start = enc['input_ids'].shape[1]

    class AllEmitted(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return _all_emitted(input_ids[:, start:], eos)
    saved = model.generation_config
    cfg = (GenerationConfig.from_model_config(model.config) if getattr(saved, '_from_model_config', False)
           else _copy.deepcopy(saved))
    cfg.eos_token_id = None
    cfg._from_model_config = False
    model.generation_config = cfg
    try:
        out = model.generate(**enc, generation_config=cfg, do_sample=False, num_beams=1,
                             max_new_tokens=max_new_tokens, pad_token_id=pad_token_id,
                             stopping_criteria=StoppingCriteriaList([AllEmitted()]))
    finally:
        model.generation_config = saved
    return cut_at_eos(out[:, start:].tolist(), set(eos))


def _llm_eval(model, dataset, args, t):
    from accelerate import Accelerator
    from torch.utils.data import DataLoader
    from utils.datasets_ext import collate_for
    tok = args.tokenizer
    gb = int(getattr(args, 'stage_c_gen_batch', None) or GEN_BATCH)
    limit = getattr(args, 'stage_c_eval_limit', None)   # smoke runs only; None = the whole test set
    if limit:
        dataset = dataset.select(range(min(int(limit), len(dataset))))
    acc = Accelerator()
    model.eval()
    model = acc.prepare(model)
    dev = acc.device
    preds, refs = [], []
    prompts, references = list(dataset['prompt']), list(dataset['reference'])
    side = tok.truncation_side
    tok.truncation_side = 'left'   # a prompt longer than 512 tokens keeps its end ("### Response:")
    for i in range(0, len(prompts), gb):
        enc = tok(prompts[i:i + gb], return_tensors='pt', padding=True, truncation=True, max_length=512)
        enc = {k: v.to(dev) for k, v in enc.items() if k in ('input_ids', 'attention_mask')}
        with torch.no_grad():
            rows = greedy_generate(acc.unwrap_model(model), enc, tok.pad_token_id)
        preds += tok.batch_decode(rows, skip_special_tokens=True)
        refs += references[i:i + gb]
    tok.truncation_side = side
    gen = rouge_l_mean(preds, refs)
    # the authors' teacher-forced metric
    loader = DataLoader(dataset, collate_fn=collate_for(args, train=False), batch_size=gb)
    tf = []
    for batch in loader:
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.no_grad():
            pr = model(**batch).logits.argmax(-1).cpu().numpy()
        lab = batch['labels'].cpu().numpy().copy()
        lab[lab == -100] = tok.pad_token_id
        tf.append(rouge_l_mean(tok.batch_decode(pr, skip_special_tokens=True),
                               tok.batch_decode(lab, skip_special_tokens=True)))
    from utils.mem import release_accelerator, release_amp_wrapper   # CP-10d 0040: AMP-wrapper cycle (utils/mem.py)
    release_amp_wrapper(model)
    release_accelerator(acc)
    args.logger.info({'rougeL_gen': gen, 'rougeL_tf': float(np.mean(tf))}, main_process_only=True)
    return gen, {'rougeL_tf': float(np.mean(tf)), 'n_eval': len(preds)}


def evaluate_task(model, dataset, args, t, stats=False):
    """(primary metric, extras dict). CIFAR-100 / DomainNet: accuracy; LEDGAR: macro-F1; instruction data: ROUGE-L
    (greedy generation)."""
    from utils.datasets_ext import task_kind
    k = task_kind(args)
    if k == 'image':
        if stats:
            from utils.prism_eval import prism_eval
            a, s = prism_eval(model, dataset, args, t)
            return a, {'stats': s}
        from test import test_vit
        a, _ = test_vit(model, dataset, args, t)
        return a, {}
    if k == 'text_cls':
        from test import test_ledgar
        ma, mi, _ = test_ledgar(model, dataset, args, t)
        return ma, {'micro_f1': mi}
    return _llm_eval(model, dataset, args, t)


METRIC_NAME = {'image': 'accuracy', 'text_cls': 'macro_f1', 'causal_lm': 'rougeL_gen'}
