"""Training micro-batching for LEDGAR (CP-10d 0052, docs/STAGE_D.md amendment 2026-12-24).

One optimizer step on a batch of n rows is computed in chunks of at most m rows: each chunk's mean loss is scaled by
(its rows / n) and back-propagated, the gradients add up in .grad, and optimizer.step() runs once. For a loss that is
the mean over ROWS (sequence classification: BertForSequenceClassification's CrossEntropyLoss), the summed gradient
equals the full-batch gradient up to floating-point summation order. Not valid for a token-mean loss (causal LM):
the engine refuses micro-batching for anything but text classification.

Dropout (FullBatchDropout): every nn.Dropout of the model (BERT's embedding / attention / output / classifier dropout
and PEFT's lora_dropout) draws ONE mask for the whole batch of n rows, at its first call in the first chunk, in the
same call order as a full-batch forward; chunk k uses rows [k*m, k*m + rows) of it. Each nn.Dropout module is called
once per forward in BERT and PEFT LoRA (one module per layer and adapter), so the mask is keyed by the module; a
second call of the same module within a chunk (activation recomputation under non-reentrant checkpointing, as
fedplora's plora_recompute) reuses the same mask, as a recomputation must. So
  - the masks, and the amount of RNG consumed, do not depend on m (m = n is the full-batch step under this dropout);
  - the update with m < n equals the update with m = n within floating-point tolerance, and every later random draw
    (data shuffling, client sampling) is identical whatever m is.
The masks are Bernoulli(1 - p) scaled by 1 / (1 - p), as nn.Dropout, drawn with torch's bernoulli_ on the module's
device; they are kept as bool until the step ends (BERT-base, 128 x 512 tokens: about 0.4 GB per attention layer).
Stock nn.Dropout draws through a fused kernel, so its masks are different draws from the same distribution: every
LEDGAR arm of this repository's engines uses this dropout when train_micro_batch is set (all alike); the original
Fed-HeLLo engine (fedhello_original, exclusive_original, straggler_original) runs unmodified, full batch.
"""
import torch
import torch.nn as nn


def rows_of(batch):
    return next(v for v in batch.values() if torch.is_tensor(v)).shape[0]


def chunks(batch, m):
    """Consecutive row chunks of a dict batch (tensors with n rows are sliced, anything else is passed as is)."""
    n = rows_of(batch)
    if not m or m >= n:
        return [batch]
    return [{k: (v[s:s + m] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v)
             for k, v in batch.items()} for s in range(0, n, m)]


class FullBatchDropout(object):
    """Context manager: while active, every nn.Dropout in `model` that is training with p > 0 uses a full-batch mask
    (see the module doc). Call .chunk(start) before each chunk's forward with the chunk's first row index."""

    def __init__(self, model, n):
        self.model, self.n = model, n
        self.masks, self.start, self.saved = {}, 0, []

    def chunk(self, start):
        self.start = start

    def _forward(self, mod):
        me = self

        def fwd(x):
            if not mod.training or mod.p == 0.0:
                return x
            if mod.p >= 1.0:
                return x * 0.0
            key = id(mod)
            if key not in me.masks:
                if me.start != 0:
                    raise RuntimeError('FullBatchDropout: a dropout module first called after the first chunk')
                shape = (me.n,) + tuple(x.shape[1:])
                me.masks[key] = torch.empty(shape, device=x.device, dtype=x.dtype).bernoulli_(1.0 - mod.p).bool()
            mask = me.masks[key][me.start:me.start + x.shape[0]]
            if mask.shape != x.shape:
                raise RuntimeError(f'FullBatchDropout: input {tuple(x.shape)} is not batch-first for a batch of '
                                   f'{me.n} rows (chunk at row {me.start})')
            return x * mask.to(x.dtype) / (1.0 - mod.p)
        return fwd

    def __enter__(self):
        for mod in self.model.modules():
            if isinstance(mod, nn.Dropout):
                self.saved.append((mod, mod.__dict__.get('forward')))
                mod.forward = self._forward(mod)
        return self

    def __exit__(self, *exc):
        for mod, old in self.saved:
            if old is None:
                del mod.forward
            else:
                mod.forward = old
        self.saved, self.masks = [], {}
        return False


def micro_backward(model, batch, m, backward):
    """Forward + backward of one batch in chunks of at most m rows (m = None or >= rows: one chunk, same dropout).
    backward(loss) is accelerator.backward. Returns the batch's mean loss (detached), as model(**batch).loss."""
    n = rows_of(batch)
    total = None
    with FullBatchDropout(model, n) as fd:
        s = 0
        for part in chunks(batch, m):
            fd.chunk(s)
            r = rows_of(part)
            loss = model(**part).loss * (float(r) / n)
            backward(loss)
            total = loss.detach() if total is None else total + loss.detach()
            s += r
    return total
