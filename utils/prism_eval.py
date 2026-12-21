"""Evaluation with prediction statistics for the FedPRISM engine (CP-10d).

prism_eval(model, dataset, args, batch_size) runs the same loop as test.test_vit (same DataLoader, same collate,
same Accelerator preparation, same argmax, same `evaluate` accuracy), so the accuracy is identical, and it also
returns, from the same forward passes:
  n_classes_pred  number of distinct predicted classes (1 = single-class collapse)
  entropy         mean predictive entropy of softmax(logits), in nats, computed in fp32
  logit_norm      mean L2 norm of the logit vector
It draws from the torch RNG exactly as test_vit does (one DataLoader iterator).
"""
import evaluate
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from torch.utils.data import DataLoader
from tqdm import tqdm

from test import collate_fn


def prism_eval(model, dataset, args, t, batch_size=None):
    metric = evaluate.load('accuracy')
    accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    model.eval()
    loader = DataLoader(dataset, collate_fn=collate_fn, batch_size=batch_size or args.batch_size)
    loader, model = accelerator.prepare(loader, model)
    seen = torch.zeros(1024, dtype=torch.bool)
    ent_sum, norm_sum, n = 0.0, 0.0, 0
    for _, batch in tqdm(enumerate(loader), desc='Evaluating Round: ' + str(t), total=len(loader),
                         disable=(not accelerator.is_local_main_process)):
        with torch.no_grad():
            outputs = model(**batch)
        logits = outputs.logits
        predictions = logits.argmax(dim=-1)
        predictions, references = accelerator.gather_for_metrics((predictions, batch['labels']))
        metric.add_batch(predictions=predictions, references=references)
        lg = accelerator.gather_for_metrics(logits).float()
        p = torch.softmax(lg, dim=-1)
        ent_sum += float(-(p * torch.log(p.clamp_min(1e-30))).sum(-1).sum())
        norm_sum += float(lg.norm(dim=-1).sum())
        n += lg.shape[0]
        seen[predictions.cpu().long().clamp(0, 1023)] = True
    acc = metric.compute()['accuracy']
    args.logger.info({'accuracy': acc}, main_process_only=True)
    from utils.mem import release_accelerator, release_amp_wrapper   # CP-10d 0040: AMP-wrapper cycle (utils/mem.py)
    release_amp_wrapper(model)
    release_accelerator(accelerator)
    return acc, {'n_classes_pred': int(seen.sum()), 'entropy': ent_sum / max(n, 1), 'logit_norm': norm_sum / max(n, 1)}
