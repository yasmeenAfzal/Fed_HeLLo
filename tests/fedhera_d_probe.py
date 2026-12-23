"""CP-10d 0046 test helper: run main.py (the real engine path) with FedHera-D observed.

    python tests/fedhera_d_probe.py <out.jsonl> --config_name <conf> --seed 0

utils.fedhera_d.FactorDirection.client_hook is wrapped: for every hook call (one per local step) the edited prefix
gradients are compared with d = (1 - beta) g - beta ||g|| m_hat, where m_hat is recomputed here from the stored server
direction u_k and the prefix factors as installed (no project code is used for the expectation), and one JSON line
per call is appended to <out.jsonl>. end_round is wrapped to check u_k = (after - before) / ||after - before||.
Nothing in the engine is changed; the wrappers call the originals.
"""
import json
import os
import runpy
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT = sys.argv.pop(1)

from utils import fedhera_d as FD  # noqa: E402

_orig_hook, _orig_end = FD.FactorDirection.client_hook, FD.FactorDirection.end_round
_round = [0]


def _write(row):
    with open(OUT, 'a') as f:
        f.write(json.dumps(row) + '\n')


def end_round(self, before, after):
    _orig_end(self, before, after)
    dev = 0.0
    for k in after:
        d = after[k].double() - before[k].double()
        n = float(torch.linalg.norm(d))
        if n > 0:
            dev = max(dev, float((self.u[k].double() - d / n).abs().max()))
        else:
            assert k not in self.u
    _write({'end_round': True, 'round': _round[0], 'u_dev': dev, 'n_dir': len(self.u)})
    _round[0] += 1


def client_hook(self, pt):
    exp = []
    for k, r in pt.records.items():
        rm = int(r['r_main'])
        if rm <= 0 or k not in self.u:
            continue
        m, ad = r['module'], r['adapter']
        A = m.lora_A[ad].weight.detach()[:rm].double().cpu()
        B = m.lora_B[ad].weight.detach()[:, :rm].double().cpu()
        u = self.u[k].double()
        ma, mb = r['scale'] * (B.t() @ u), r['scale'] * (u @ A.t())
        nrm = float(torch.sqrt((ma ** 2).sum() + (mb ** 2).sum()))
        if nrm > 0:
            exp.append((m.lora_A[ad].weight, m.lora_B[ad].weight, rm, ma / nrm, mb / nrm))
    h = _orig_hook(self, pt)
    if h is None:
        _write({'hook': None, 'round': _round[0], 'beta': self.beta, 'expected_modules': len(exp)})
        return None
    beta = self.beta

    def wrapped(model, accelerator=None):
        want, n_edit = [], 0
        for wa, wb, rm, ma, mb in exp:
            if wa.grad is None or wb.grad is None:
                continue
            ga, gb = wa.grad[:rm].double().cpu(), wb.grad[:, :rm].double().cpu()
            gn = float(torch.sqrt((ga ** 2).sum() + (gb ** 2).sum()))
            want.append((wa, wb, rm, (1 - beta) * ga - beta * gn * ma, (1 - beta) * gb - beta * gn * mb,
                         wa.grad[rm:].clone(), wb.grad[:, rm:].clone()))
        h(model, accelerator)
        dev, rest = 0.0, 0.0
        for wa, wb, rm, ea, eb, ra, rb in want:
            n_edit += 1
            sc = max(1e-12, float(ea.abs().max()), float(eb.abs().max()))
            dev = max(dev, float((wa.grad[:rm].double().cpu() - ea).abs().max()) / sc,
                      float((wb.grad[:, :rm].double().cpu() - eb).abs().max()) / sc)
            rest = max(rest, float((wa.grad[rm:] - ra).abs().max()) if ra.numel() else 0.0,
                       float((wb.grad[:, rm:] - rb).abs().max()) if rb.numel() else 0.0)
        _write({'hook': True, 'round': _round[0], 'beta': beta, 'modules': n_edit, 'rel_dev': dev,
                'untouched_dev': rest})
    return wrapped


FD.FactorDirection.client_hook = client_hook
FD.FactorDirection.end_round = end_round
sys.argv[0] = os.path.join(REPO, 'main.py')
runpy.run_path(sys.argv[0], run_name='__main__')
