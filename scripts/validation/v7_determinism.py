"""V7 (docs/VALIDATION.md): determinism. Two runs of the same config, seed and device model must give identical train
loss, client schedule and global LoRA tensors (lora_r<t>.pt, written with prism_save_lora) in every round.

  python scripts/validation/v7_determinism.py <run dir A> <run dir B>             # same model: bit-identical required
  python scripts/validation/v7_determinism.py <run dir A> <run dir B> --report    # other model: report the sizes only

Bit-identical means |d train_loss| == 0 and max |d LoRA| == 0 (not a tolerance). --report prints the same table and
the test accuracy difference per evaluated round, and always exits 0 (differences across device models are expected
and are reported, not judged).
"""
import argparse
import json
import sys
from pathlib import Path

import torch


def _jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []


def compare(a, b, report=False, out=print):
    a, b = Path(a), Path(b)
    ra, rb = _jl(a / 'rounds.jsonl'), _jl(b / 'rounds.jsonl')
    ok = len(ra) == len(rb) and len(ra) > 0
    out(f'rounds: {len(ra)} vs {len(rb)}')
    worst_l, worst_w = 0.0, 0.0
    for t, (p, q) in enumerate(zip(ra, rb)):
        dl = abs(p['train_loss'] - q['train_loss'])
        fa, fb = a / f'lora_r{t}.pt', b / f'lora_r{t}.pt'
        if fa.exists() and fb.exists():
            ta, tb = torch.load(fa), torch.load(fb)
            dw = max(float((ta[k].double() - tb[k].double()).abs().max()) for k in ta) if sorted(ta) == sorted(tb) \
                else float('inf')
            nw = len(ta)
        else:
            dw, nw = None, 0
        same_sel = p.get('selected') == q.get('selected')
        good = dl == 0.0 and dw == 0.0 and same_sel
        ok &= good
        worst_l = max(worst_l, dl)
        worst_w = max(worst_w, dw if dw is not None else 0.0)
        out(f'round {t}: |d train_loss| {dl:.3e}, max |d LoRA| ' + ('missing' if dw is None else f'{dw:.3e}')
            + f' ({nw} tensors), same clients {same_sel}' + ('' if report else f' -> {"IDENTICAL" if good else "DIFFERENT"}'))
    ea = {e['round']: e for e in _jl(a / 'eval.jsonl')}
    eb = {e['round']: e for e in _jl(b / 'eval.jsonl')}
    for t in sorted(set(ea) & set(eb)):
        x, y = ea[t].get('test_acc'), eb[t].get('test_acc')
        if x is not None and y is not None:
            out(f'eval round {t}: test_acc {x:.4f} vs {y:.4f} (|d| {abs(x - y):.4f})')
    out(f'max |d train_loss| {worst_l:.3e}, max |d LoRA| {worst_w:.3e}')
    if report:
        out('V7 cross-model: reported above (no pass/fail)')
        return True
    out('V7 DETERMINISM PASS (bit-identical)' if ok else 'V7 DETERMINISM FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--report', action='store_true')
    x = ap.parse_args()
    sys.exit(0 if compare(x.a, x.b, x.report) else 1)


if __name__ == '__main__':
    main()
