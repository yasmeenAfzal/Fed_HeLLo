"""CP-1 golden capture for the Fed-HeLLo bone engine (``ffm_fedavg_depthffm_fim``).

Runs the UNMODIFIED public engine on a tiny configuration and records, per round:
  - the allocation map ``args.block_ids_list`` (and ``rank_list``: absent in the public code, stored as null)
  - the FIM per-layer values and KMeans labels on FIM rounds
  - the sampled clients, in training order
  - the local training loss of every client
  - SHA-256 of every LoRA and classifier tensor of the global model after aggregation (fp32 bytes)
  - hashes of the numpy, torch CPU, torch CUDA and Python ``random`` states, after allocation + client
    selection (at the first local update of the round) and after aggregation
  - the test accuracy on the tiny test subset

Nothing in the engine, solver, aggregator or data code is edited. The capture only wraps functions that
the engine module looked up at import time (``load_partition``, ``LocalUpdate``, ``FIMCalculator``,
``average_lora_depthfl``, ``weighted_average_lora_depthfl``, ``test_vit``). Each wrapper calls the original
and only reads its inputs and outputs; none draws random numbers.

Tiny-setup knobs that the engine has no config key for:
  - ``golden_samples_per_client``: each client keeps the first N of its partition indices (sorted), after
    the normal partition of the full train set
  - ``golden_test_samples``: the test set is cut to its first N images

The run happens inside a scratch directory, so a ``data/dataset/cifar100/cifar100_dict_users.pik`` left in
the repo by an earlier ``--freeze_datasplit 1`` run can never be loaded (issue 4.9).

Usage (repo root):
  python tests/golden/capture.py --precision no   --out tests/golden/fedhello_bone_cpu    # CPU, fp32
  python tests/golden/capture.py --precision fp16 --out tests/golden/fedhello_bone_gpu    # GPU, as the paper runs
Writes ``<out>.json`` and ``<out>_tensors.pt``.
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = 'experiments/golden/image_cifar100_vit_fedavg_depthffm_fim-bone_tiny_pat10.yaml'


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config_name', default=DEFAULT_CONFIG, help='relative to config/, as in main.py')
    p.add_argument('--engine', choices=['fedhello', 'fedprism'], default='fedhello',
                   help="fedhello: ffm_fedavg_depthffm_fim (golden); fedprism: ffm_prism (CP-8 equivalence)")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--precision', choices=['no', 'fp16'], default='no',
                   help="accelerate mixed precision; 'fp16' reproduces accelerate_single_gpu.yaml")
    p.add_argument('--out', required=True, help='output prefix, e.g. tests/golden/fedhello_bone_cpu')
    p.add_argument('--workdir', default=None, help='scratch directory (default: <out>_run)')
    return p.parse_args()


def main():
    cli = parse()
    out = Path(cli.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(cli.workdir).resolve() if cli.workdir else Path(str(out) + '_run')
    workdir.mkdir(parents=True, exist_ok=True)

    # Same effect as `accelerate launch --config_file accelerate_single_gpu.yaml` (1 process, no
    # distribution): accelerate reads the precision from this variable in every Accelerator() call.
    os.environ['ACCELERATE_MIXED_PRECISION'] = cli.precision

    sys.path.insert(0, str(REPO))
    os.chdir(workdir)

    import numpy as np
    import torch
    import transformers, peft, accelerate, datasets, sklearn
    from mmengine.config import Config
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from accelerate.logging import get_logger
    import logging

    if cli.engine == 'fedhello':
        import algorithms.engine.ffm_fedavg_depthffm_fim as E
        run_engine = lambda a: E.ffm_fedavg_depthffm_fim(a)
    else:
        import algorithms.engine.ffm_prism as E
        run_engine = lambda a: E.ffm_prism(a)

    # ------------------------------------------------------------------ args, exactly as main.py builds them
    config = Config.fromfile(str(REPO / 'config' / cli.config_name))
    for k, v in dict(gpu=0, seed=cli.seed, repeat=1, vis_label_diversity=0, freeze_datasplit=0,
                     config_name=cli.config_name).items():
        setattr(config, k, v)
    meta_args = config
    meta_args.accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    meta_args.device = meta_args.accelerator.device
    logging.basicConfig(level=logging.INFO)
    meta_args.logger = get_logger('golden')
    meta_args.log_path = str(workdir / 'log')
    os.makedirs(meta_args.log_path, exist_ok=True)
    meta_args.model_save_path = os.path.join(meta_args.log_path, 'checkpoints')

    n_per_client = int(meta_args.golden_samples_per_client)
    n_test = int(meta_args.golden_test_samples)

    # ------------------------------------------------------------------ hashing helpers
    def sha(b):
        return hashlib.sha256(b).hexdigest()

    def tensor_sha(t):
        return sha(t.detach().to('cpu', torch.float32).contiguous().numpy().tobytes())

    def rng_hashes():
        st = np.random.get_state()
        h = {
            'numpy': sha(st[1].tobytes() + repr(st[2:]).encode()),
            'torch_cpu': sha(torch.get_rng_state().numpy().tobytes()),
            'python': sha(repr(random.getstate()).encode()),
        }
        if torch.cuda.is_available():
            h['torch_cuda'] = sha(b''.join(s.numpy().tobytes() for s in torch.cuda.get_rng_state_all()))
        return h

    rec = {'rounds': {}}
    tensors = {}
    state = {'round': None}

    def R(t):
        return rec['rounds'].setdefault(str(t), {
            'block_ids_list': None, 'rank_list': None, 'local_lr': None,
            'fim': None, 'fim_cluster_labels': None,
            'selected': [], 'losses': [], 'no_weight_lora': [],
            'rng_after_selection': None, 'rng_after_aggregation': None,
            'global_sha': None, 'test_acc': None,
        })

    # ------------------------------------------------------------------ wrappers (read-only)
    orig_load_partition = E.load_partition

    def load_partition(args):
        res = list(orig_load_partition(args))
        dict_users = res[5]
        assert len(dict_users) == args.num_users, \
            f'partition has {len(dict_users)} users, config says {args.num_users}'
        full = [sorted(int(x) for x in dict_users[i]) for i in range(len(dict_users))]
        rec['partition'] = {
            'sha_full': sha(json.dumps(full).encode()),
            'sizes_full': [len(f) for f in full],
        }
        for i in range(len(dict_users)):
            assert len(full[i]) >= n_per_client, f'client {i} has only {len(full[i])} samples'
            dict_users[i] = set(full[i][:n_per_client])
        rec['partition']['kept'] = [sorted(dict_users[i]) for i in range(len(dict_users))]
        res[2] = torch.utils.data.Subset(res[2], list(range(n_test)))
        rec['partition']['n_test'] = n_test
        rec['partition']['n_fim'] = len(res[6]) if res[6] is not None else None
        return tuple(res)

    E.load_partition = load_partition

    def recording(base):
        """Subclass ``base`` so that its first lora_tuning call of a round records the round state."""
        class Recording(base):
            def lora_tuning(self, model, ldr_train, args, client_index, client_real_id, round, hete_group_id):
                r = R(round)
                if state['round'] != round:
                    state['round'] = round
                    r['rng_after_selection'] = rng_hashes()
                    r['block_ids_list'] = [[int(x) for x in b] for b in args.block_ids_list]
                    r['rank_list'] = copy.deepcopy(getattr(args, 'rank_list', None))
                    r['local_lr'] = float(args.local_lr)
                out_ = super().lora_tuning(model, ldr_train, args, client_index, client_real_id, round, hete_group_id)
                r['selected'].append(int(client_real_id))
                r['losses'].append(None if out_[1] is None else float(out_[1]))
                r['no_weight_lora'].append(sorted(int(x) for x in out_[2]))
                return out_
        Recording.__name__ = base.__name__
        return Recording

    E.LocalUpdate = recording(E.LocalUpdate)
    # The fedprism engine trains with LocalUpdateExactFreeze when fix_freeze_match is on.
    if hasattr(E, 'LocalUpdateExactFreeze'):
        E.LocalUpdateExactFreeze = recording(E.LocalUpdateExactFreeze)

    OrigFIM = E.FIMCalculator

    class FIMCalculator(OrigFIM):
        def compute_fim(self, *a, **k):
            fim = super().compute_fim(*a, **k)
            nxt = 0 if state['round'] is None else state['round'] + 1
            R(nxt)['fim'] = {name: float(v) for name, v in sorted(fim.items())}
            return fim

        @staticmethod
        def bottom_k_layers(input_dict, k):  # a staticmethod in the original too
            keys, labels = OrigFIM.bottom_k_layers(input_dict, k)
            nxt = 0 if state['round'] is None else state['round'] + 1
            R(nxt)['fim_cluster_labels'] = [int(x) for x in labels]
            return keys, labels

    E.FIMCalculator = FIMCalculator

    def wrap_agg(fn):
        def agg(*a, **k):
            g = fn(*a, **k)
            t = state['round']
            r = R(t)
            keep = {key: v for key, v in g.items() if 'lora' in key or 'classifier' in key}
            r['global_sha'] = {key: tensor_sha(v) for key, v in sorted(keep.items())}
            tensors[str(t)] = {key: v.detach().to('cpu', torch.float32).clone() for key, v in keep.items()}
            r['rng_after_aggregation'] = rng_hashes()
            return g
        return agg

    if cli.engine == 'fedhello':
        E.average_lora_depthfl = wrap_agg(E.average_lora_depthfl)
        E.weighted_average_lora_depthfl = wrap_agg(E.weighted_average_lora_depthfl)
    else:
        orig_prism = E.prism_average_lora

        def prism_agg(*a, **k):
            g, diag = orig_prism(*a, **k)
            wrap_agg(lambda: g)()
            return g, diag
        E.prism_average_lora = prism_agg

    orig_test_vit = E.test_vit

    def test_vit(model, dataset, args, t):
        acc, loss = orig_test_vit(model, dataset, args, t)
        R(t)['test_acc'] = float(acc)
        return acc, loss

    E.test_vit = test_vit

    # ------------------------------------------------------------------ seeding, exactly as main.py (r = 0)
    args = copy.deepcopy(meta_args)
    torch.manual_seed(args.seed + 0)
    np.random.seed(args.seed + 0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # main.py never seeds Python `random`. The public engine path does not use it; seeding it here only
    # makes its state hash comparable, so a future change that starts using it is caught.
    random.seed(args.seed)

    t0 = time.time()
    best, metric_keys = run_engine(args)
    elapsed = time.time() - t0

    rec['meta'] = {
        'engine': cli.engine,
        'config_name': cli.config_name,
        'config_sha': sha((REPO / 'config' / cli.config_name).read_bytes()),
        'seed': cli.seed,
        'precision': cli.precision,
        'device': str(meta_args.device),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'versions': {
            'python': platform.python_version(), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
            'transformers': transformers.__version__, 'peft': peft.__version__,
            'accelerate': accelerate.__version__, 'datasets': datasets.__version__,
            'numpy': np.__version__, 'sklearn': sklearn.__version__,
        },
        'best_result': [float(x) for x in best],
        'elapsed_s': round(elapsed, 1),
    }
    with open(str(out) + '.json', 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    torch.save(tensors, str(out) + '_tensors.pt')
    print(f'GOLDEN written: {out}.json  ({len(rec["rounds"])} rounds, {elapsed:.1f}s)')


if __name__ == '__main__':
    main()
