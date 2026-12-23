"""Stage D (final confirmation) registry, CP-10d 0035: the PRE-REGISTERED run set of docs/STAGE_D.md in code, used by
the planner (plan.py), the single submit script (submit_stage_d.sh) and the analysis (stats.py,
`significance.py --stage-d`). DRAFT until Yasmeen freezes docs/STAGE_D.md; nothing here may change after the first
Stage D run starts. Method slot: FedPRISM = the winner of B4, read from docs/B4_RECORD.json (record_b4.py)."""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'scripts', 'stage_c'))
import make_configs as mc  # noqa: E402

# STAGE_D_B4_RECORD: another path for the record (tests only)
B4_RECORD = os.environ.get('STAGE_D_B4_RECORD') or os.path.join(REPO, 'docs', 'B4_RECORD.json')
# B4 candidate set (docs/PRISM_R.md "B4 update"); config arm name -> description
CANDIDATES = {'fedprism': 'FedPRISM r16 (frozen S2)', 'fedprism_r32': 'FedPRISM r32', 'fedprism_r64': 'FedPRISM r64',
              'fedhera_prismagg_m2': 'FedHera + PRISM (M2 client side)', 'fedprism_r': 'FedPRISM-R'}
# the run loader names runs of sc_fedprism / cp10_fedprism by their flags (scripts/analysis/cp10_runs.canonical_arm)
RESULT_ARM = {'fedprism': 'fedprism_s2'}

SEEDS_FULL = [10, 11, 12, 13, 14]      # fresh; never used before Stage D
SEEDS_SHORT = [10, 11, 12]             # secondary 500-round and LLM settings (decided here, before any run)
DATASETS = ['cifar100', 'ledgar', 'domainnet121', 'natural_instruction', 'dolly15k']
MAIN = mc.main_settings()              # {dataset: '<split>_roc631'}

# PRIMARY family: FedPRISM - B on each dataset's main setting, Holm across the 5 datasets, one family per B
PRIMARY_BASELINES = ['fedhello_original', 'fedra', 'hetlora', 'fedhera_m2', 'fedhera_m1', 'fedplora']
# the unmodified original engine has no causal-LM path: on NI / Dolly the fedhello_original slot is fedhello_fixed
# (Fed-HeLLo through the fedprism engine with the shared fixes); flagged in docs/STAGE_D.md as an open decision
LLM_SUBSTITUTE = {'fedhello_original': 'fedhello_fixed'}
# SECONDARY S2: other baselines and the fixed ablation (fedhello_fixed) on the main settings
S2_ARMS = ['fedhello_fixed', 'straggler', 'exclusive', 'flexlora', 'flora', 'flexlora_samples', 'flora_samples',
           'fedhello_fedavgm_m05', 'straggler_original', 'exclusive_original']
# SECONDARY S3: the CIFAR-100 CP-10 settings (budget 3/6/12, k = 5, 500 rounds), confirmation-style configs
S3_SETTINGS = ['staged_budget_3_6_12', 'staged_k5', 'staged_r500']   # = confirm_* configs, own folders
S3_ARMS = ['fedhello_original', 'fedhello_fixed']
# SECONDARY S4 (CP-10d 0041, amendment 2026-12-22): "PRISM as a plug-in", OPT-IN (blocks must name 'S4'):
# X + PRISM server aggregation vs plain X, on the main settings of the classification datasets, seeds 10-12. The plain
# arms are already runs of P (hetlora) and S2 (flexlora); S4 adds only the +PRISM arms.
S4_DATASETS = list(mc.S4_DATASETS)
S4_ARMS = dict(mc.S4_ARMS)              # {plug-in arm: plain arm}
S4_SEEDS = [10, 11, 12]
# SECONDARY S5 (CP-10d 0044, amendment 2026-12-23b, no results seen): pre-registered ablations of the method on the
# FedHera client side (native tiers), OPT-IN (blocks must name 'S5'): docs/ALGORITHM.md section 8 A5' / A5 / A4 and
# the momentum controls A1m (FedHera M2 + FedAvgM m0.5 / lr1.0 and m0.9 / lr0.1) against fedhera_prismagg_m2 (the
# reference; its seeds 10-12 are P runs when it is the B4 winner, else S5 runs them) on the CIFAR-100 and DomainNet-121
# main settings, seeds 10-12. Each arm is timed and placed by its base arm (same client work).
# CP-10d 0045 (amendment 2026-12-23c): + fedhera_prismagg_noshrink (A3), fedhera_agg_renorm_only (A1r),
# fedhera_agg_exclude_only (A1x); seeds 10-14 for every S5 arm.
S5_DATASETS = list(mc.S5_DATASETS)
S5_REFERENCE = mc.S5_REFERENCE
S5_ARMS = list(mc.S5_ARMS)
S5_SEEDS = [10, 11, 12, 13, 14]       # CP-10d 0045 (amendment 2026-12-23c): was 10-12 (0044)
S5_SEEDS_0044 = [10, 11, 12]          # the block as amendment 2026-12-23b registered it (make_submit's 'added' line)
S5_ARMS_0044 = ['fedhera_prismagg_meanonly', 'fedhera_prismagg_s1only', 'fedhera_prismagg_nogate', 'fedhera_m2_fedavgm',
                'fedhera_m2_fedavgm_m09']
OPT_IN = ('S4', 'S5')                  # blocks that are their own jobs and are submitted only when named


def timing_arm(arm):
    """The arm whose measured time / peak memory a run uses: S4 plug-in arms their plain arm, S5 arms their base arm
    (fedhera_prismagg_m2, or fedhera_m2 for the momentum controls: client work identical, only the server rule differs);
    else the arm itself."""
    if arm in S4_ARMS:
        return S4_ARMS[arm]
    if arm in S5_ARMS:
        return mc.S5_ARMS[arm][2]
    return arm


# CP-10d 0042 (amendment 2026-12-23, compute budget, no results seen): S1 (the other settings) only on CIFAR-100 and
# DomainNet-121, all their non-main settings, seeds 10-12
S1_DATASETS = ['cifar100', 'domainnet121']
S1_SEEDS = [10, 11, 12]

MARGIN, ALPHA = 0.010, 0.05            # same bar as CP-10 (docs/PRISM.md); metric scale 0-1 for every dataset
TIME_FACTOR = 2.0                      # time limit = max(4 h, 2 x measured s/round x rounds), capped at 7 days
MIN_HOURS, MAX_HOURS = 4.0, 7 * 24.0   # (Yasmeen, 2026-12-20, CP-10d 0037)
CONCURRENT_PER_QOS = 8                 # for the expected wall-clock time only


def min_hours(ds, rounds_):
    return MIN_HOURS


# frozen files (docs/STAGE_D.md "Status"): their sha256 is in docs/B4_RECORD.json
FROZEN = {'stage_d_frozen_sha256': os.path.join(REPO, 'docs', 'STAGE_D.md'),
          'stage_d_registry_sha256': os.path.abspath(__file__)}


def sha256_of(path):
    import hashlib
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()
PACK_LLM = 1                           # NI / Dolly: one arm per job


def baseline_arm(ds, b):
    return LLM_SUBSTITUTE.get(b, b) if ds in mc.LLM else b


def result_arm(arm):
    return RESULT_ARM.get(arm, arm)


def config_arm(result):
    inv = {v: k for k, v in RESULT_ARM.items()}
    return inv.get(result, result)


def stage_c_config(ds, setting, arm):
    return f'experiments/stage_c/{ds}/{setting}/sc_{arm}.yaml'


def cp10_config(setting, arm):
    return f'experiments/fedprism_cp10/{setting}/cp10_{arm}.yaml'


def exists(rel):
    return os.path.exists(os.path.join(REPO, 'config', rel))


def read_b4(path=None, require_final=True):
    """(record, None) when docs/B4_RECORD.json exists and is valid, else (None, reason). Valid for Stage D (default):
    status 'final' (the pre-registered full-pool check is recorded) and docs/STAGE_D.md / this file unchanged since
    freezing. require_final=False accepts the provisional record (planning only)."""
    path = path or B4_RECORD
    if not os.path.exists(path):
        return None, f'B4 has not been recorded ({os.path.relpath(path, REPO)} does not exist; scripts/stage_d/record_b4.py)'
    try:
        rec = json.load(open(path))
    except json.JSONDecodeError as e:
        return None, f'{path}: not valid JSON ({e})'
    for k in ('winner', 'recorded_by', 'date', 'b4_report', 'b4_report_sha256'):
        if not rec.get(k):
            return None, f'{path}: missing {k!r}'
    if rec['winner'] not in CANDIDATES:
        return None, f"{path}: winner {rec['winner']!r} is not a B4 candidate ({', '.join(CANDIDATES)})"
    miss = missing_configs(rec['winner'])
    if miss:
        return None, f"winner {rec['winner']!r} has no config for {len(miss)} Stage D runs, e.g. {miss[0]}"
    if require_final:
        if rec.get('status') != 'final':
            return None, (f"B4 is {rec.get('status', 'not final')}: the pre-registered full-pool check has not been "
                          "recorded (prism_r_report.py --b4-full-pool, then record_b4.py --finalize)")
        for k, f in FROZEN.items():
            if rec.get(k) != sha256_of(f):
                return None, f'{os.path.relpath(f, REPO)} changed after Stage D was frozen ({k} does not match)'
    return rec, None


def missing_configs(winner):
    return sorted({j['config'] for j in jobs(winner, check=False) if not exists(j['config'])})


def _setting_key_sc(ds, setting):
    return f'{ds}/{setting}'


def jobs(winner, check=True, blocks=('P', 'S1', 'S2', 'S3')):
    """Every Stage D run: dict(block, dataset, setting_key, config, arm (config name), result_arm, seed), de-duplicated
    on (config, seed); the first block that needs a run owns it."""
    out, seen = [], set()

    def add(block, ds, key, cfg, arm, seeds):
        for s in seeds:
            if (cfg, s) in seen:
                continue
            seen.add((cfg, s))
            out.append(dict(block=block, dataset=ds, setting_key=key, config=cfg, arm=arm, result_arm=result_arm(arm),
                            seed=s))
    for ds in DATASETS:
        main = MAIN[ds]
        arms = [winner] + [baseline_arm(ds, b) for b in PRIMARY_BASELINES]
        if 'P' in blocks:
            for a in arms:
                add('P', ds, _setting_key_sc(ds, main), stage_c_config(ds, main, a), a, SEEDS_FULL)
        if 'S2' in blocks:
            for a in S2_ARMS:
                if a.endswith('_original') and ds not in mc.ORIGINAL_OK:
                    continue
                add('S2', ds, _setting_key_sc(ds, main), stage_c_config(ds, main, a), a, SEEDS_FULL)
        if 'S1' in blocks and ds in S1_DATASETS:
            for split in mc.DATASETS[ds]['splits']:
                for roc in mc.ROC:
                    setting = f'{split}_{roc}'
                    if setting == main:
                        continue
                    seeds = S1_SEEDS
                    for a in arms:
                        add('S1', ds, _setting_key_sc(ds, setting), stage_c_config(ds, setting, a), a, seeds)
    if 'S4' in blocks:
        for ds in S4_DATASETS:
            for a in S4_ARMS:
                add('S4', ds, _setting_key_sc(ds, MAIN[ds]), stage_c_config(ds, MAIN[ds], a), a, S4_SEEDS)
    if 'S5' in blocks:
        for ds in S5_DATASETS:
            for a in [S5_REFERENCE] + S5_ARMS:   # the reference is owned by P when it is the winner (de-duplicated)
                add('S5', ds, _setting_key_sc(ds, MAIN[ds]), stage_c_config(ds, MAIN[ds], a), a, S5_SEEDS)
    if 'S3' in blocks:
        for st in S3_SETTINGS:
            seeds = SEEDS_SHORT if rounds(cp10_config(st, 'fedprism')) >= 500 else SEEDS_FULL
            for a in [winner] + S3_ARMS:
                add('S3', 'cifar100', st, cp10_config(st, a), a, seeds)
    if check:
        miss = sorted({j['config'] for j in out if not exists(j['config'])})
        if miss:
            raise FileNotFoundError(f'{len(miss)} Stage D configs missing, e.g. {miss[0]}')
    return out


_ROUNDS = {}


def rounds(rel):
    """The config's round count (mmengine, as main.py reads it)."""
    if rel not in _ROUNDS:
        from mmengine.config import Config
        p = os.path.join(REPO, 'config', rel)
        if not os.path.exists(p):   # a candidate without configs (FedPRISM-R): use the setting's fedprism config
            p = os.path.join(os.path.dirname(p), os.path.basename(p).split('_')[0] + '_fedprism.yaml')
        _ROUNDS[rel] = int(Config.fromfile(p).round)
    return _ROUNDS[rel]
