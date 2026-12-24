"""Writes config/experiments/stage_c/ (CP-10d 0030, docs/STAGE_C.md): one base per dataset, one setting per
(dataset, split, RoC) and one file per arm. Deterministic; tests/test_stage_c.py checks that the committed tree equals
the output of this script, so the files are never edited by hand.

    python scripts/stage_c/make_configs.py            # (re)write the tree
    python scripts/stage_c/make_configs.py --check    # exit 1 if the committed tree differs
"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, 'config', 'experiments', 'stage_c')

BONE12 = ['1/9', '1/9', '1/9', '2/27', '2/27', '1/27', '1/27', '1/27', '2/27', '1/9', '1/9', '1/9']   # paper config
# 24-layer bone prior: the 12-layer prior with every entry repeated for two consecutive layers and halved (the authors'
# 24-layer prior is not published; docs/STAGE_C.md, Deviations)
BONE24 = [x for v in ['1/18', '1/18', '1/18', '1/27', '1/27', '1/54', '1/54', '1/54', '1/27', '1/18', '1/18', '1/18']
          for x in (v, v)]

ROC = {'roc631': '[6/10, 3/10, 1/10]', 'roc111': '[1/3, 1/3, 1/3]'}

# split name -> (paper notation, keys)
def _pat(k, domain=False):
    keys = {'iid': 0, 'noniid_type': 'pathological', 'pat_num_cls': k, 'partition_mode': 'dir'}
    if domain:
        keys['num_domain_per_client'] = 1
    return keys


DATASETS = {
    'cifar100': dict(
        title='CIFAR-100 / ViT-base', metric='top-1 accuracy',
        splits={'iid': ('IID', {'iid': 1}), 'pat20': ('20/1.0', _pat(20)), 'pat10': ('10/1.0', _pat(10))},
        main='pat10'),
    'ledgar': dict(
        title='LEDGAR / BERT-base', metric='macro-F1',
        splits={'iid': ('IID', {'iid': 1}), 'pat20': ('20/1.0', _pat(20)), 'pat10': ('10/1.0', _pat(10))},
        main='pat10'),
    'domainnet121': dict(
        title='DomainNet-121 / ViT-base', metric='top-1 accuracy',
        splits={'iid': ('IID', {'iid': 1}), 'pat25d1': ('25/D1', _pat(25, True)), 'pat15d1': ('15/D1', _pat(15, True))},
        main='pat15d1'),
    'natural_instruction': dict(
        title='Natural Instructions / DataJuicer-1B', metric='ROUGE-L (greedy generation)',
        splits={'iid': ('IID', {'iid': 1}), 'pat20': ('20/1.0', _pat(20)), 'pat15': ('15/1.0', _pat(15))},
        main='pat15'),
    'dolly15k': dict(
        title='Dolly-15k / OPT-1.3B', metric='ROUGE-L (greedy generation)',
        splits={'iid': ('IID', {'iid': 1}), 'pat3': ('3/1.0', _pat(3)), 'pat1': ('1/1.0', _pat(1))},
        main='pat1'),
}
LLM = ('natural_instruction', 'dolly15k')
ORIGINAL_OK = ('cifar100', 'ledgar', 'domainnet121')   # utils/original_adapter.py

SHARED = """# CP-10 shared flags, identical for every arm (as config/experiments/fedprism_cp10)
method: fedprism
fix_freeze_match: true
fix_lr_decay: false
prism_schedule: private
# Stage C / D runs are confirmation-style: no validation hold-out, test every round, evaluation isolated from training
prism_val_holdout: 0
prism_eval_schedule: every
prism_eval_isolate_rng: true
"""


LLM_SCHEDULE = ("# CP-10d 0041 (docs/STAGE_D.md, amendment 2026-12-22): the test set is evaluated in rounds 5, 10, 15 and "
                "16-25 (1-based),\n# i.e. every 5th round and each of the last 10; the endpoint (mean of the last 10 "
                "rounds) uses the same\n# 10 evaluations as every-round testing. Generation dominates the cost "
                "(docs/STAGE_C.md, LLM evaluation cost).\n"
                "prism_eval_schedule: sparse\nprism_eval_test_every: 5\nprism_eval_test_last: 10\n")


def _list(v):
    return '[' + ', '.join(v) + ']'


def base_yaml(ds):
    if ds == 'cifar100':
        return ("_base_ : ['../../cifar100_vit_lora/depthffm_fim/image_cifar100_vit_fedavg_depthffm_fim-6_9_12-bone_"
                "noniid-pat_10_dir-noprior-s50-e50.yaml']\n"
                "# Stage C base, CIFAR-100 / ViT-base: the paper config (500 rounds, batch 128, lr 0.01, 100 clients, 10 "
                "per round,\n# budgets 6/9/12, bone prior, T_RGD = T_FIM = 50); the split and RoC come from setting.yaml.\n"
                + SHARED + "prism_eval_stats: true\n")
    head = "_base_ : ['../../base_ffm.yaml']\n"
    common = ("tau: 1\noptimizer: adamw\nlocal_momentum: 0.5\ndecay_weight: 0.99\nglobal_momentum: 0.9\n"
              "lr_scheduler_type: linear\nlr_step_size: 1\noptimizer_weight_decay: 0.0\nattack: None\ndefend: None\n"
              "peft: lora\nmodel_heterogeneity: depthffm_fim\nnoniid_type: pathological\npartition_mode: dir\n")
    if ds == 'ledgar':
        body = ("# Stage C base, LEDGAR / BERT-base (paper section V-A): 100 clients, 10 per round, 500 rounds, batch "
                "128, LoRA r 16\n# alpha 16 on query/value (original model_setup), budgets 6/9/12, bone prior, "
                "T_RGD = T_FIM = 50, FIM proxy 50.\n"
                "num_users: 100\nnum_selected_users: 10\nround: 500\nbatch_size: 128\ntest_batch_size: 128\n"
                "local_lr: 0.0005   # A PRIORI, not in the paper or the public code (docs/STAGE_C.md, Open decisions)\n"
                "model: bert-base-uncased\ndata_type: text\ndataset: ledgar\nlora_layer: 12\n"
                "heterogeneous_group0_lora: 6\nheterogeneous_group1_lora: 9\nheterogeneous_group2_lora: 12\n"
                f"layer_prob: {_list(BONE12)}\nfim_every_iter: 50\nfim_prior_epoch: 50\n")
        stats = "prism_eval_stats: false\n"
    elif ds == 'domainnet121':
        body = ("# Stage C base, DomainNet-121 / ViT-base (paper section V-A): 100 clients, 10 per round, 500 rounds, "
                "batch 32, LoRA r 16\n# alpha 16 on query/value, budgets 6/9/12, bone prior, T_RGD = T_FIM = 50, FIM "
                "proxy 1000.\n"
                "num_users: 100\nnum_selected_users: 10\nround: 500\nbatch_size: 32\ntest_batch_size: 128\n"
                "local_lr: 0.01   # as the authors' ViT configs (CIFAR-100); not stated for DomainNet-121\n"
                "model: google/vit-base-patch16-224-in21k\ndata_type: image\ndataset: domainnet121\nlora_layer: 12\n"
                "heterogeneous_group0_lora: 6\nheterogeneous_group1_lora: 9\nheterogeneous_group2_lora: 12\n"
                f"layer_prob: {_list(BONE12)}\nfim_every_iter: 50\nfim_prior_epoch: 50\n")
        stats = "prism_eval_stats: true\n"
    else:
        model = 'datajuicer/LLaMA-1B-dj-refine-150B' if ds == 'natural_instruction' else 'facebook/opt-1.3b'
        name = 'Natural Instructions / DataJuicer-1B' if ds == 'natural_instruction' else 'Dolly-15k / OPT-1.3B'
        body = (f"# Stage C base, {name} (paper section V-A): 50 clients, 10 per round, 25 rounds, batch 1, LoRA "
                "r 8 alpha 16\n# dropout 0.1 on q_proj/v_proj (utils/model_ext.py), budgets l/2, 3l/4, l = 12/18/24, "
                "T_RGD = 1, T_FIM = 2, FIM proxy 50.\n"
                "num_users: 50\nnum_selected_users: 10\nround: 25\nbatch_size: 1\ntest_batch_size: 1\n"
                "local_lr: 0.0003   # A PRIORI: Alpaca-LoRA's default (the authors' prompt template); not in the paper\n"
                f"model: {model}\ndata_type: text\ndataset: {ds}\n"
                "lora_layer: 24   # checked against the model's layer count at setup (utils/model_ext.py)\n"
                "heterogeneous_group0_lora: 12\nheterogeneous_group1_lora: 18\nheterogeneous_group2_lora: 24\n"
                f"layer_prob: {_list(BONE24)}\nfim_every_iter: 2\nfim_prior_epoch: 1\n"
                "stage_c_gen_batch: 32   # generation batch for ROUGE-L (greedy, 128 new tokens, left padding; utils/eval_ext.py)\n"
                "stage_c_eval_micro: 8   # CP-10d 0042 (docs/STAGE_D.md, amendment 2026-12-23): each batch of 32 runs "
                "through the model\n# in chunks of 8 rows with the batch's own padding (lower evaluation peak memory; "
                "results identical, tests/test_cp10d_0042.py)\n")
        stats = "prism_eval_stats: false\n"
    shared = SHARED
    if ds in LLM:   # CP-10d 0041, docs/STAGE_D.md amendment 2026-12-22 (Yasmeen): NI / Dolly test schedule
        shared = SHARED.replace('prism_eval_schedule: every\n', LLM_SCHEDULE)
        assert shared != SHARED
    return head + body + common + shared + stats


def setting_yaml(ds, split, roc):
    note, keys = DATASETS[ds]['splits'][split]
    lines = ["_base_ : ['../base.yaml']",
             f"# Stage C setting: {DATASETS[ds]['title']}, split {note}, RoC {roc[3]}:{roc[4]}:{roc[5]}"
             + (' (MAIN setting of this dataset)' if split == DATASETS[ds]['main'] and roc == 'roc631' else ''),
             f"heterogeneous_group: {ROC[roc]}"]
    for k, v in keys.items():
        lines.append(f'{k}: {v}')
    return '\n'.join(lines) + '\n'


def arms(ds):
    llm = ds in LLM
    a = {
        'fedprism': "# FedPRISM, FROZEN as S2 (docs/PRISM.md); in Stage D the method slot is the B4 winner (docs/STAGE_D.md)\n"
                    "prism_alloc: prism\nprism_agg: adaptive\nprism_kalman: true\nprism_stage2: s2\nweighting: uniform\n",
        'fedhello_fixed': "# Fed-HeLLo (bone prior + FIM allocation, plain average) through the fedprism engine, shared fix flags\n"
                          "prism_alloc: fedhello\nprism_agg: eq3\nprism_kalman: false\nweighting: uniform\n",
        'fedhello_fedavgm_m05': "# Fed-HeLLo + FedAvgM, momentum 0.5, server_lr 0.5 (fixed a priori, as CP-10)\n"
                                "prism_alloc: fedhello\nprism_agg: eq3\nprism_kalman: false\nweighting: uniform\n"
                                "server_momentum: 0.5\nserver_lr: 0.5\n",
        'fedhera_m1': "# FedHera port, M1 (matched upload), docs/FEDHERA_PORT.md\n"
                      "method: fedhera\nfedhera_tiers: matched\nfedhera_agg: fedhera\nweighting: uniform\n",
        'fedhera_m2': "# FedHera port, M2 (their native tiers (4,32) / (8,48) / (16,64), safety 1.1)\n"
                      "method: fedhera\nfedhera_tiers: native\nfedhera_agg: fedhera\nweighting: uniform\n",
        'fedhera_prismagg_m2': "# B4 candidate FedHera + PRISM: FedHera M2 client side, PRISM per-module server estimator (S2 flags)\n"
                               "method: fedhera\nfedhera_tiers: native\nfedhera_agg: prism\nweighting: uniform\n"
                               "prism_agg: adaptive\nprism_kalman: true\nprism_stage2: s2\n",
    }
    for r in (32, 64):
        alpha = 2 * r if llm else r
        base_r = 8 if llm else 16
        a[f'fedprism_r{r}'] = (f"# B4 candidate: frozen S2 FedPRISM with LoRA rank {r} (alpha {alpha}: alpha / r as at the "
                               f"default rank {base_r})\n"
                               "prism_alloc: prism\nprism_agg: adaptive\nprism_kalman: true\nprism_stage2: s2\n"
                               f"weighting: uniform\nprism_lora_r: {r}\nprism_lora_alpha: {alpha}\n")
    # ---- baselines (CP-10d 0032, docs/BASELINES.md)
    l = 24 if llm else 12
    half, every = list(range(0, l, 2)), list(range(l))
    ranks = '[1, 1, 8]' if llm else '[1, 4, 16]'
    a['fedra'] = ("# FedRA (as the Fed-HeLLo paper describes it): a new random allocation map every round (uniform layer "
                  "scores), tier budgets as\n# the setting, each layer averaged over the clients that trained it (Eq. 3)\n"
                  "prism_alloc: uniform\nprism_agg: eq3\nprism_kalman: false\nweighting: uniform\n")
    a['straggler'] = (f"# Straggler learning: every client trains the same l/2 = {l // 2} layers (the paper config's "
                      "every-other-layer set), every round\n"
                      "prism_alloc: static\nprism_agg: eq3\nprism_kalman: false\nweighting: uniform\n"
                      + ''.join(f'heterogeneous_group{g}_lora: {l // 2}\n' for g in range(3))
                      + f"prism_static_layers: [{_list(map(str, half))}, {_list(map(str, half))}, {_list(map(str, half))}]\n")
    a['exclusive'] = ("# Exclusive learning: only the clients that can train every layer (top tier) take part; the others "
                      "train nothing\nprism_alloc: static\nprism_agg: eq3\nprism_kalman: false\nweighting: uniform\n"
                      f"heterogeneous_group0_lora: 0\nheterogeneous_group1_lora: 0\nheterogeneous_group2_lora: {l}\n"
                      f"prism_static_layers: [[], [], {_list(map(str, every))}]\n")
    for mode, name in (('hetlora', 'HETLoRA'), ('flexlora', 'FlexLoRA'), ('flora', 'FLoRA')):
        a[mode] = (f"# {name}: per-tier LoRA ranks {ranks} (paper), every layer, the authors' aggregator "
                   "(algorithms/engine/ffm_rankhet.py)\n"
                   f"method: rankhet\nrankhet_mode: {mode}\nrankhet_ranks: {ranks}\nrankhet_weighting: authors\n"
                   "weighting: uniform\n")
    a['fedplora'] = (f"# Fed-PLoRA (TNI-playground/Fed-PLoRA@778c69b, ported to peft 0.10.0): P = model LoRA rank parallel "
                     f"rank-1 adapters,\n# tier g trains {ranks} of them (random, every layer), ParallelFedAgg "
                     "(algorithms/engine/ffm_rankhet.py, docs/BASELINES.md)\n"
                     f"method: rankhet\nrankhet_mode: fedplora\nrankhet_ranks: {ranks}\nrankhet_weighting: authors\n"
                     "weighting: uniform\n")
    for mode, name in (('flexlora', 'FlexLoRA'), ('flora', 'FLoRA')):
        a[f'{mode}_samples'] = (f"# {name} with its own paper's sample-size weighting (secondary; ffm_rankhet.py)\n"
                                f"method: rankhet\nrankhet_mode: {mode}\nrankhet_ranks: {ranks}\n"
                                "rankhet_weighting: samples\nweighting: uniform\n")
    if ds in ORIGINAL_OK:
        lst = lambda v: '[' + ', '.join(map(str, v)) + ']'
        a['straggler_original'] = ("# Straggler learning through the UNMODIFIED original depthfl engine (paper config 6_6_6 "
                                   "pattern)" + ("" if ds == 'cifar100' else "; main.py rebinds DatasetSplit"
                                                 + (" and load_partition" if ds == 'domainnet121' else "")) +
                                   "\nmethod: ffm_fedavg\nmodel_heterogeneity: depthfl\n"
                                   + ''.join(f'heterogeneous_group{g}_lora: {lst(half)}\n' for g in range(3)))
        a['exclusive_original'] = ("# Exclusive learning through the UNMODIFIED original depthfl engine (paper config 0_0_12)"
                                   "\nmethod: ffm_fedavg\nmodel_heterogeneity: depthfl\n"
                                   "heterogeneous_group0_lora: []\nheterogeneous_group1_lora: []\n"
                                   f"heterogeneous_group2_lora: {lst(every)}\n")
    if ds in ORIGINAL_OK:
        a['fedhello_original'] = ("# The UNMODIFIED original Fed-HeLLo engine (ffm_fedavg + depthffm_fim)"
                                  + ("" if ds == 'cifar100' else "; off CIFAR-100 main.py rebinds DatasetSplit"
                                     + (" and load_partition" if ds == 'domainnet121' else "")
                                     + " only (utils/original_adapter.py)") +
                                  "\nmethod: ffm_fedavg\nmodel_heterogeneity: depthffm_fim\n")
    return a


S4_DATASETS = ('cifar100', 'ledgar', 'domainnet121')   # CP-10d 0041: Stage D block S4, main settings only
S4_ARMS = {'hetlora_prism': 'hetlora', 'flexlora_prism': 'flexlora'}


def s4_arm(ds, arm):
    """Block S4 "PRISM as a plug-in" (docs/STAGE_D.md, amendment 2026-12-22): the plain baseline's config plus the
    PRISM server aggregation with the frozen S2 flags (algorithms/engine/ffm_rankhet.py rankhet_agg prism). Not part of
    arms() (so not in the smoke plan); its time is the plain arm's measurement (scripts/stage_d/plan.py)."""
    plain = S4_ARMS[arm]
    return ("_base_ : ['./sc_%s.yaml']\n" % plain +
            f"# Stage D block S4: {plain} + PRISM server aggregation (frozen S2: prism_agg adaptive, Kalman, stage2 s2;\n"
            "# inclusion probability 1, the baseline's own client weights). Client side identical to the plain arm.\n"
            "rankhet_agg: prism\nprism_agg: adaptive\nprism_kalman: true\nprism_stage2: s2\n")


# CP-10d 0044: Stage D block S5 (docs/STAGE_D.md, amendment 2026-12-23b), the pre-registered ablations of the method
# on the FedHera client side (native tiers): {arm: (docs/ALGORITHM.md section 8 marker, what, base arm, flags that change)}
S5_DATASETS = ('cifar100', 'domainnet121')
S5_REFERENCE = 'fedhera_prismagg_m2'
S5_ARMS = {
    'fedhera_prismagg_meanonly': ("A5'", 'contributor-renormalised weighted mean only (no shrinkage, no Kalman, no gate)',
                                  S5_REFERENCE, {'prism_kalman': False, 'prism_stage2': None}),
    'fedhera_prismagg_s1only': ('A5', 'S1 shrinkage every round, no temporal filter (no Kalman, no gate)',
                                S5_REFERENCE, {'prism_kalman': False, 'prism_stage2': 's1'}),
    'fedhera_prismagg_nogate': ('A4', 'Kalman filter output every round, no S2 gate',
                                S5_REFERENCE, {'prism_kalman': True, 'prism_stage2': None}),
    # "is PRISM just momentum?": FedHera M2 (its own sum) with FedAvgM on the dense update
    'fedhera_m2_fedavgm': ('A1m', 'FedHera M2 aggregation with server momentum 0.5, server lr 1.0 on the dense update',
                           'fedhera_m2', {'server_momentum': 0.5, 'server_lr': 1.0}),
    'fedhera_m2_fedavgm_m09': ('A1m', 'FedHera M2 aggregation with server momentum 0.9, server lr 0.1 on the dense update',
                               'fedhera_m2', {'server_momentum': 0.9, 'server_lr': 0.1}),
    # CP-10d 0045 (amendment 2026-12-23c): leave-one-out of the shrinkage, and the two changes of PRISM's mean
    'fedhera_prismagg_noshrink': ('A3', 'the method with the closed gate applying the raw mean (S2b): full minus the S1 '
                                  'shrinkage', S5_REFERENCE, {'prism_stage2': 's2b'}),
    'fedhera_agg_renorm_only': ('A1r', "FedHera M2's sum with the weights of each module renormalised over its uploaders "
                                '(tail-only uploads kept)', 'fedhera_m2', {'fedhera_agg_renorm': True}),
    'fedhera_agg_exclude_only': ('A1x', "FedHera M2's sum without tail-only uploads (r_main = 0), weights w_i over S_t "
                                 'not renormalised', 'fedhera_m2', {'fedhera_agg_exclude_tail': True}),
}


def _yaml_value(v):
    return 'null' if v is None else ('true' if v is True else ('false' if v is False else str(v)))


def s5_arm(ds, arm):
    """Block S5: the base arm's config (the method, or FedHera M2 for the momentum controls) with only the listed flags
    changed; client side, tiers and every other key identical."""
    marker, what, base, flags = S5_ARMS[arm]
    return ("_base_ : ['./sc_%s.yaml']\n" % base +
            f"# Stage D block S5 (ablation {marker} of docs/ALGORITHM.md section 8): {what}.\n"
            f"# Identical to sc_{base}.yaml (FedHera M2 client side) except these flags.\n"
            + ''.join(f'{k}: {_yaml_value(v)}\n' for k, v in flags.items()))


# CP-10d 0052 (docs/STAGE_D.md, amendment 2026-12-24b): LEDGAR training in chunks of 32 rows of each batch of 128
# (utils/micro_batch.py: same update within fp tolerance, full-batch dropout masks), every arm of this repository's
# engines; the *_original arms run the unmodified original engine (full batch) and get no key.
TRAIN_MICRO = {'ledgar': "# CP-10d 0052: each batch of 128 in chunks of 32 rows, one optimizer step (STAGE_D amendment "
                         "2026-12-24b)\ntrain_micro_batch: 32\n"}


def tree():
    files = {}
    for ds in S4_DATASETS:
        for arm in S4_ARMS:
            files[os.path.join(ds, DATASETS[ds]['main'] + '_roc631', f'sc_{arm}.yaml')] = s4_arm(ds, arm)
    for ds in S5_DATASETS:
        for arm in S5_ARMS:
            files[os.path.join(ds, DATASETS[ds]['main'] + '_roc631', f'sc_{arm}.yaml')] = s5_arm(ds, arm)
    for ds, d in DATASETS.items():
        files[os.path.join(ds, 'base.yaml')] = base_yaml(ds)
        for split in d['splits']:
            for roc in ROC:
                sd = os.path.join(ds, f'{split}_{roc}')
                files[os.path.join(sd, 'setting.yaml')] = setting_yaml(ds, split, roc)
                for arm, body in arms(ds).items():
                    if ds in TRAIN_MICRO and not arm.endswith('_original'):
                        body += TRAIN_MICRO[ds]
                    files[os.path.join(sd, f'sc_{arm}.yaml')] = "_base_ : ['./setting.yaml']\n" + body
    return files


def main_settings():
    """{dataset: main setting directory name} (non-IID, RoC 6:3:1)."""
    return {ds: f"{d['main']}_roc631" for ds, d in DATASETS.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args(argv)
    files = tree()
    bad = []
    for rel, txt in sorted(files.items()):
        p = os.path.join(OUT, rel)
        if a.check:
            if not os.path.isfile(p) or open(p).read() != txt:
                bad.append(rel)
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            f.write(txt)
    if a.check:
        extra = []
        for root, _, fs in os.walk(OUT):
            for f in fs:
                rel = os.path.relpath(os.path.join(root, f), OUT)
                if rel not in files:
                    extra.append(rel)
        if bad or extra:
            print('differs:', bad[:10], 'extra:', extra[:10])
            return 1
        print(f'OK {len(files)} files')
        return 0
    print(f'wrote {len(files)} files under {OUT}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
