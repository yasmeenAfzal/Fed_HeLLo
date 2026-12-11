"""Guard test comparison (patch 0007c): packed + sparse evaluation vs unpacked + every-round evaluation.

Usage: python tests/guard_compare.py <unpacked run dir> <packed run dir> [--tol 1e-6]
Passes when, in every round, the train loss and every global LoRA tensor (lora_r<t>.pt) agree within tol.
"""
import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--tol', type=float, default=1e-6)
    x = ap.parse_args()
    a, b = Path(x.a).resolve(), Path(x.b).resolve()
    ra = [json.loads(l) for l in (a / 'rounds.jsonl').read_text().splitlines() if l.strip()]
    rb = [json.loads(l) for l in (b / 'rounds.jsonl').read_text().splitlines() if l.strip()]
    ok = len(ra) == len(rb) and len(ra) > 0
    print(f'rounds: {len(ra)} vs {len(rb)}')
    for t, (p, q) in enumerate(zip(ra, rb)):
        dl = abs(p['train_loss'] - q['train_loss'])
        ta, tb = torch.load(a / f'lora_r{t}.pt'), torch.load(b / f'lora_r{t}.pt')
        dw = max(float((ta[k].double() - tb[k].double()).abs().max()) for k in ta) if sorted(ta) == sorted(tb) else float('inf')
        same_sel = p['selected'] == q['selected']
        good = dl <= x.tol and dw <= x.tol and same_sel
        ok &= good
        print(f'round {t}: |d train_loss| {dl:.3e}, max |d LoRA| {dw:.3e}, same clients {same_sel} -> {"OK" if good else "FAIL"}')
    print('GUARD PASS' if ok else 'GUARD FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
