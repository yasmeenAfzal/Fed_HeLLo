"""FIM for the causal LMs (CP-10d 0030, docs/STAGE_C.md). The original utils/fim_calculator.FIMCalculator (never
modified) back-propagates logits.gather(1, labels) per sample, which is defined for classifiers only. For
LlamaForCausalLM / OPTForCausalLM the authors' later code (TNI-playground/FedFM, Fed-pilot/utils/fim_calculator.py,
commit 8e503fa) back-propagates the batch language-model loss instead, once per sample index of the batch (batch size
1 in the paper); everything else is the original loop, including its use of the first batch of a fresh iterator on
every pass (the original behaviour, kept). FIMCalculatorExt.fim_diag is that function; aggregation, layer naming and
the k-means grouping are inherited unchanged."""
import sys
import time

import torch

from utils.fim_calculator import FIMCalculator, move_dict_to_device


class FIMCalculatorExt(FIMCalculator):

    def compute_fim(self, empirical=True, verbose=True, every_n=None):
        all_fims = self.fim_diag_causal(self.model, self.test_data, samples_no=self.num_samples, device=self.device,
                                        verbose=verbose, every_n=every_n)
        return self.aggregate_fisher_information(all_fims, self.model_name)

    @staticmethod
    def fim_diag_causal(model, data_loader, samples_no=None, device=None, verbose=False, every_n=None):
        model.eval()
        fim = {n: torch.zeros_like(p) for n, p in model.named_parameters()
               if p.requires_grad and 'classifier' not in n}
        seen_no, last, tic, all_fims = 0, 0, time.time(), {}
        while samples_no is None or seen_no < samples_no:
            data_iterator = iter(data_loader)
            try:
                batch = next(data_iterator)
            except StopIteration:
                if samples_no is None:
                    break
                data_iterator = iter(data_loader)
                batch = next(data_iterator)
            move_dict_to_device(batch, device)
            loss = model(**batch).loss
            idx, batch_size = 0, batch['input_ids'].size(0)
            while idx < batch_size and (samples_no is None or seen_no < samples_no):
                model.zero_grad()
                torch.autograd.backward(loss, retain_graph=True)
                for n, p in model.named_parameters():
                    if p.requires_grad and 'classifier' not in n:
                        fim[n] += p.grad * p.grad
                        fim[n].detach_()
                seen_no += 1
                idx += 1
                if every_n and seen_no % every_n == 0:
                    all_fims[seen_no] = {n: f.clone().div_(seen_no).detach_() for n, f in fim.items()}
        if verbose:
            sys.stdout.write(f'\rSamples: {seen_no:5d}. ({time.time() - tic:.1f} s)\n')
        for n in fim:
            fim[n] /= float(seen_no)
        all_fims[seen_no] = fim
        return all_fims


def fim_calculator(args, model, loader):
    from utils.datasets_ext import task_kind
    cls = FIMCalculatorExt if task_kind(args) == 'causal_lm' else FIMCalculator
    return cls(args, model, loader)
