#!/bin/bash
# CP-10 / CP-10b: FedPRISM vs Fed-HeLLo, CIFAR-100 bone pat-10, RoC 6:3:1, fix_freeze_match on, fix_lr_decay off,
# prism_schedule private, fp16. One array job, one task per arm:
#   0 fedprism   1 fedprism_nokalman   2 fedhello   3 fedhello_fedavgm_m05   4 fedhello_fedavgm_m09
# Parameters (environment, via --export=ALL,...):
#   SETTING  main (default) | budget_3_6_12 | k5 | r500      -> config/experiments/fedprism_cp10/<SETTING>/
#   SEED     0 (default), 1, 2, ...
#   ARMS     colon-separated arm names (sbatch --export splits on commas); the array index picks one (default: the five arms listed above)
#   ENV_NAME fedhello (default)
# GPU type: #SBATCH lines cannot read --export variables, so partition and QOS are set on the sbatch command line.
# Use scripts/sbatch/submit_cp10.sh, which also refuses to put the arms of one (setting, seed) on two GPU types:
#   GPU=L40 SETTING=main SEED=1 ARRAY=0-4 TIME=02:00:00 scripts/sbatch/submit_cp10.sh
#   GPU=RTX6000 SETTING=k5 SEED=0 ARRAY=0-4 TIME=03:00:00 scripts/sbatch/submit_cp10.sh
# Direct use (defaults below are L40):
#   sbatch --export=ALL,SETTING=main,SEED=1 --array=0-4 scripts/sbatch/cp10_arms.sbatch
#   sbatch --export=ALL,SETTING=r500,SEED=0 --array=0-4 --time=2-00:00:00 scripts/sbatch/cp10_arms.sbatch
# Logs are linked under log/cp10_<array_job_id>_seed<SEED>/<SETTING>/<arm>. Compare afterwards:
#   python scripts/analysis/compare_cp10.py log/cp10_*
# Resume is not implemented yet (deferred): a task that hits the time limit must be re-run from round 0.
#SBATCH --job-name=fedprism-cp10
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH --signal=USR1@600
#SBATCH --output=cp10_%A_%a.out
#SBATCH --error=cp10_%A_%a.err

set -uo pipefail
ENV_NAME="${ENV_NAME:-fedhello}"
SETTING="${SETTING:-main}"
SEED="${SEED:-0}"
ARMS_CSV="${ARMS:-fedprism:fedprism_nokalman:fedhello:fedhello_fedavgm_m05:fedhello_fedavgm_m09}"
IFS=: read -r -a ARMS <<< "$ARMS_CSV"
ARM="${ARMS[$SLURM_ARRAY_TASK_ID]}"
CONFIG="experiments/fedprism_cp10/${SETTING}/cp10_${ARM}.yaml"
[ -f "config/$CONFIG" ] || { echo "!! config/$CONFIG not found (SETTING=$SETTING)"; exit 2; }

source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh   # CP-10d 0009: exact device model; GPU_TYPE is set by submit_cp10.sh / submit_gpu.sh
assert_gpu_model "${GPU_TYPE:-}"
echo "== array job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID: $ARM, setting $SETTING, seed $SEED, on $SLURMD_NODENAME, $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import sys, torch, transformers, peft, accelerate, datasets, numpy, sklearn; print(sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, accelerate.__version__, datasets.__version__, numpy.__version__, sklearn.__version__)"

ACC_CFG=accelerate_single_gpu.yaml    # the fp16 single-GPU config the August runs and the CP-1 golden used
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }

export FEDPRISM_RUN_TAG="job${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_seed${SEED}"
RES="log/cp10_${SLURM_ARRAY_JOB_ID}_seed${SEED}/${SETTING}"
export FEDPRISM_LINK="$RES/$ARM"   # the engine links its run dir here at start (a killed run is still found)
echo "== partition $SLURM_JOB_PARTITION, GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
OUT="cp10_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
echo "== run $CONFIG, seed $SEED"
accelerate launch --config_file "$ACC_CFG" main.py --config_name "$CONFIG" --seed "$SEED"
RC=$?

RUN_DIR=$(grep -m1 '^\[PRISM\] run_dir ' "$OUT" | awk '{print $3}')
mkdir -p "$RES"
if [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ]; then
  ln -sfn "$RUN_DIR" "$RES/$ARM"
  echo "== logs: $RUN_DIR (linked as $RES/$ARM)"
else
  echo "!! run_dir not found in $OUT"
fi
echo "== done $(date), exit $RC"
exit $RC
