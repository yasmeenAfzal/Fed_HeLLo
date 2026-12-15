"""V5 (docs/VALIDATION.md), invariants on dumped server steps and the run's logs:
  - a layer with no uploader is unchanged, bit for bit;
  - only uploaded layers change, and every non-LoRA key (classifier head) is unchanged in the default regime
    (aggregate_head false: no client uploads the head) -- also from rounds.jsonl head_change_norm == 0 every round;
  - bytes_up logged in rounds.jsonl equals the bytes of the dumped uploads (fp32 elements x 4) for the dumped rounds.
Download bytes are not logged by the engine (only FedPRISM-D's extra); they are reported analytically: the global
LoRA tensors of every layer, fp32, per selected client.

  python scripts/validation/v5_invariants.py <dump dir> [<run dir (the prism* dir with rounds.jsonl)>]
Without a run dir only the dump invariants are checked (no bytes_up / head_change_norm comparison).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main(dump_dir, run_dir=None):
    rounds = {} if run_dir is None else \
        {json.loads(x)['round']: json.loads(x) for x in Path(run_dir, 'rounds.jsonl').read_text().splitlines()}
    files = sorted(Path(dump_dir).glob('server_round*.pt'))
    ok = bool(files)
    if not files:
        print(f'  no server_round*.pt in {dump_dir}')
    for f in files:
        d = torch.load(f)
        t = d['round']
        lora = {k for ks in d['layer_keys'].values() for k in ks}
        uploaded = set().union(*[set(u) for u in d['uploads']]) if d['uploads'] else set()
        msgs = []
        for j, ks in d['layer_keys'].items():
            changed = any(not np.array_equal(d['global_before'][k], d['global_after'][k]) for k in ks)
            up = any(all(k in u for k in ks) for u in d['uploads'])
            if not up and changed:
                msgs.append(f'layer {j} changed without an uploader')
        for k in d['global_before']:
            if k not in lora and not np.array_equal(d['global_before'][k], d['global_after'][k]):
                msgs.append(f'non-LoRA key changed: {k}')
        heads = [k for k in uploaded if k not in lora]
        if heads:
            msgs.append(f'non-LoRA keys uploaded: {heads[:3]}')
        b = sum(v.size * 4 for u in d['uploads'] for v in u.values())
        logged = rounds.get(t, {}).get('bytes_up')
        if run_dir is not None and logged != b:
            msgs.append(f'bytes_up logged {logged} vs dumped uploads {b}')
        down = len(d['uploads']) * sum(d['global_before'][k].size * 4 for k in lora)
        ok &= not msgs
        print(f'  round {t}: {len(d["uploads"])} clients, bytes_up {b} (logged {logged}), download (analytic, fp32 '
              f'LoRA) {down}' + ('' if not msgs else ' -> ' + '; '.join(msgs)))
    if run_dir is not None:
        hc = [r.get('head_change_norm') for r in rounds.values()]
        hc_ok = all(h == 0.0 for h in hc if h is not None) and any(h is not None for h in hc)
        print(f'  head_change_norm == 0 in all {sum(h is not None for h in hc)} logged rounds: {hc_ok}')
        ok &= hc_ok
    print(f'V5 invariants: {"PASS" if ok else "FAIL"}')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None) else 1)
