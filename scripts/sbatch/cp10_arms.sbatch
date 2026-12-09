#!/bin/bash
# CP-10: FedPRISM vs Fed-HeLLo, CIFAR-100 bone pat-10, RoC 6:3:1, 100 clients / 10 per round, seed 0, 100 rounds.
# One array job, one task per arm:
#   0 fedprism   1 fedprism_nokalman   2 fedhello   3 fedhello_fedavgm
# All arms: fix_freeze_match on, fix_lr_decay off, prism_schedule private (same clients every round).
# Submit from the repo root, on branch fedprism:
#   sbatch scripts/sbatch/cp10_arms.sbatch                 # env defaults to fedhello
#   sbatch --array=2 scripts/sbatch/cp10_arms.sbatch       # re-run a single arm
# Compare afterwards (login node is fine, it only reads JSONL):
#   python scripts/analysis/compare_cp10.py log/cp10_<array_job_id>
# Resume is not implemented yet (deferred): a task that hits the time limit must be re-run from round 0.
#SBATCH --job-name=fedprism-cp10
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --signal=USR1@600
#SBATCH --output=cp10_%A_%a.out
#SBATCH --error=cp10_%A_%a.err

set -uo pipefail
ENV_NAME="${1:-fedhello}"
ARMS=(fedprism fedprism_nokalman fedhello fedhello_fedavgm)
ARM="${ARMS[$SLURM_ARRAY_TASK_ID]}"
CONFIG="experiments/fedprism_cp10/cp10_${ARM}.yaml"
SEED=0

source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$SLURM_SUBMIT_DIR"
echo "== array job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID ($ARM) on $SLURMD_NODENAME, $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import sys, torch, transformers, peft, accelerate, datasets, numpy, sklearn; print(sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, accelerate.__version__, datasets.__version__, numpy.__version__, sklearn.__version__)"

ACC_CFG=accelerate_single_gpu.yaml    # the fp16 single-GPU config the August runs and the CP-1 golden used
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }

OUT="cp10_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
echo "== run $CONFIG, seed $SEED"
accelerate launch --config_file "$ACC_CFG" main.py --config_name "$CONFIG" --seed "$SEED"
RC=$?

RUN_DIR=$(grep -m1 '^\[PRISM\] run_dir ' "$OUT" | awk '{print $3}')
RES="log/cp10_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$RES"
if [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ]; then
  ln -sfn "$RUN_DIR" "$RES/$ARM"
  echo "== logs: $RUN_DIR (linked as $RES/$ARM)"
else
  echo "!! run_dir not found in $OUT"
fi
echo "== done $(date), exit $RC"
exit $RC
