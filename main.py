import torch, random, argparse, os
from algorithms.engine.ffm_fedavg_depthfl import ffm_fedavg_depthfl
from algorithms.engine.ffm_fedavg_depthffm import ffm_fedavg_depthffm
from algorithms.engine.ffm_fedavg_depthffm_fim import ffm_fedavg_depthffm_fim
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.logging import get_logger
from utils.log_utils import set_log_path

from mmengine.config import Config
import logging
from datetime import datetime
import sys
import numpy as np
import copy


os.environ['NCCL_P2P_DISABLE']='1'

def merge_config(config, args):
    for arg in vars(args):
        setattr(config, arg, getattr(args, arg))
    return config

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu',
                        type=list,
                        default=0,
                        help="GPU ID, -1 for CPU")
    parser.add_argument('--seed',
                        type=int,
                        default=1,
                        help="seed")
    parser.add_argument('--repeat', type=int, default=1, help='repeat index')
    parser.add_argument('--vis_label_diversity', type=int, default=0, help='vis_label_diversity')
    parser.add_argument('--freeze_datasplit', type=int, default=0, help='freeze to save dict_users.pik or not')
    # Modify following configure to test with different settings 
    parser.add_argument('--config_name', type=str,
                        default='experiments/cifar100_vit_lora/6_6_6/image_cifar100_vit_fedavg_depthfl-6_6_6_iid.yaml',
                        help='method configuration')

    sys.setrecursionlimit(10000)

    meta_args = parser.parse_args()
    config_path = os.path.join('config/', meta_args.config_name)
    config = Config.fromfile(config_path)
    meta_args = merge_config(config, meta_args)
    if os.environ.get('HF_DATASETS_OFFLINE', '').upper() in ('1', 'ON', 'YES', 'TRUE') and not os.environ.get('STAGE_C_LOCAL'):
        # CP-10d 0038 (offline jobs only; the original loader is not touched): its load_dataset name reads the HF cache
        # through utils.datasets_ext.cache_only_load, which also finds the copies datasets 2.18's offline lookup misses
        # (cifar100's only config is 'cifar100'); same arrow files and fingerprints as the online load.
        import utils.data_pre_process as _dpp
        from utils.datasets_ext import cache_only_load as _cache_only_load
        _dpp.load_dataset = _cache_only_load
        print('[STAGE_C] offline: dataset loads read the HF cache (utils.datasets_ext.cache_only_load)', flush=True)
    # CP-10d 0040: stop at once on a GPU whose CUDA stack cannot run what this run needs (utils/cuda_check.py), and
    # print this process's peak GPU memory at exit (STAGE_C_PEAK_MEM line; scripts/stage_c/smoke.py, utils/mem.py).
    from utils.cuda_check import startup_check as _cuda_startup_check
    from utils.mem import report_peak_at_exit as _report_peak_at_exit
    _cuda_startup_check(meta_args)
    _report_peak_at_exit()

    # meta_args.device = torch.device('cuda:{}'.format(meta_args.gpu) if torch.cuda.is_available() and meta_args.gpu != -1 else 'cpu')
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    meta_args.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
    meta_args.device = meta_args.accelerator.device
    logging.basicConfig(level=logging.INFO)
    meta_args.logger = get_logger(__name__)
    meta_args.log_path = set_log_path(meta_args)
    if meta_args.method == 'ffm_fedavg' and os.environ.get('FEDPRISM_RUN_TAG'):
        # CP-10d 0021 (logging only; the original engine is not touched): a per-job suffix, so original-engine runs
        # of the same config started in the same second by different jobs never share (and append to) one log dir.
        meta_args.log_path = meta_args.log_path + '_' + os.environ['FEDPRISM_RUN_TAG']
        os.makedirs(meta_args.log_path, exist_ok=True)
    file_name = os.path.join(meta_args.log_path, "exp_log.txt")
    meta_args.model_save_path = os.path.join(meta_args.log_path, 'checkpoints')
    
    if meta_args.accelerator.is_local_main_process:
        f = open(file_name, 'a+')  # open file in append mode
        f.write(meta_args.log_path+'\n')
        f.close()
        file_handler = logging.FileHandler(file_name)
        meta_args.logger.logger.addHandler(file_handler)

    if meta_args.method == 'ffm_fedavg' and meta_args.accelerator.is_local_main_process:
        # CP-10d 0021, logging only (reads no RNG, changes no argument): a sidecar so the analysis can pair original-
        # engine runs with the other arms by (setting, seed) and device model; and the run_dir line the sbatch reads.
        import json as _json, socket as _socket
        _meta = {'engine': 'original', 'method': meta_args.method,
                 'model_heterogeneity': getattr(meta_args, 'model_heterogeneity', None),
                 'config': {'seed': meta_args.seed, 'round': getattr(meta_args, 'round', None),
                            'config_name': meta_args.config_name, 'repeat': meta_args.repeat},
                 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 'hostname': _socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                 'start_time': datetime.now().isoformat(timespec='seconds')}
        with open(os.path.join(meta_args.log_path, 'run_meta.json'), 'w') as _f:
            _json.dump(_meta, _f, indent=1)
        print(f'[PRISM] run_dir {os.path.abspath(meta_args.log_path)}', flush=True)
        _link = os.environ.get('FEDPRISM_LINK')   # set by the CP-10 sbatch files, as the fedprism engine does
        if _link:
            os.makedirs(os.path.dirname(_link) or '.', exist_ok=True)
            if os.path.islink(_link):
                os.remove(_link)
            os.symlink(os.path.abspath(meta_args.log_path), _link)

    # for reproducibility
    score_box = []
    poisoned_ratio_box = []
    for r in range(meta_args.repeat):
        args = copy.deepcopy(meta_args)
        
        if meta_args.accelerator.is_local_main_process:
            args.logger.info('############ Case '+ str(r) + ' ############', main_process_only=True)
        torch.manual_seed(args.seed+r)
        # torch.cuda.manual_seed(args.seed+args.repeat) # avoid
        np.random.seed(args.seed+r)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        if args.method == "ffm_fedavg":
            if getattr(args, 'dataset', 'cifar100') != 'cifar100':   # CP-10d 0030, docs/STAGE_C.md
                from utils.original_adapter import adapt_original_engine
                adapt_original_engine(args)
            if args.model_heterogeneity == 'depthfl':
                best_result, metric_keys = ffm_fedavg_depthfl(args)
            elif args.model_heterogeneity == 'depthffm':
                best_result, metric_keys = ffm_fedavg_depthffm(args)     
            elif args.model_heterogeneity == 'depthffm_fim':
                best_result, metric_keys = ffm_fedavg_depthffm_fim(args)     
            else:  # added CP-10d 0013: fail loudly instead of NameError on metric_keys (no valid config affected)
                raise ValueError(f'unknown model_heterogeneity {args.model_heterogeneity!r} for method ffm_fedavg')
        elif args.method == "fedprism":  # FedPRISM (CP-8): new method, registered additively
            from algorithms.engine.ffm_prism import ffm_prism
            args.prism_seed, args.prism_repeat = args.seed + r, r   # private generators follow the repeat seed
            best_result, metric_keys = ffm_prism(args)
        elif args.method == "fedhera":  # FedHera baseline port (CP-10d 0018), registered additively
            from algorithms.engine.ffm_fedhera import ffm_fedhera
            args.prism_seed, args.prism_repeat = args.seed + r, r
            best_result, metric_keys = ffm_fedhera(args)
        elif args.method == "rankhet":  # HETLoRA / FlexLoRA / FLoRA (CP-10d 0032), registered additively
            from algorithms.engine.ffm_rankhet import ffm_rankhet
            args.prism_seed, args.prism_repeat = args.seed + r, r
            best_result, metric_keys = ffm_rankhet(args)
        else:  # added CP-10d 0013: fail loudly instead of NameError on metric_keys (no valid config affected)
            raise ValueError(f'unknown method {args.method!r}: expected ffm_fedavg, fedprism, fedhera or rankhet')
        score_box = [[] for _ in range(len(metric_keys))]
        for index, (key, value) in enumerate(metric_keys.items()):
            if value == 1:
                score_box[index].append(best_result[index])
    
    for index, (key, value) in enumerate(metric_keys.items()):
        if value == 1:
            args.logger.info('repeated '+ key +' scores: ' + str(score_box[index]), main_process_only=True)
            avg_score = np.average(score_box[index])
            args.logger.info('avg of the '+ key +' scores ' + str(avg_score), main_process_only=True)
