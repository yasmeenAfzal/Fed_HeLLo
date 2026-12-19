#!/bin/bash
# CP-10d 0035 Stage D (final confirmation) job: the arms of ONE (dataset, setting, seed) group, run concurrently on one
# GPU, one process per arm. Submitted only by scripts/stage_d/submit_stage_d.sh (it sets partition, device pin, time
# limit and the environment below). Environment: SD_CONFIGS (colon-separated config paths under config/), SD_ARMS,
# SD_SEED, SD_JOB (planner job id), GPU_TYPE. Outputs: log/stage_d_<job>/<arm>.out/.err and exit.tsv; the runs
# themselves are in the usual log tree (scripts/analysis/cp10_runs.py finds them), tagged sd<planner job>_<slurm job>.
#SBATCH --job-name=fedprism-stage-d
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=stage_d_%j.out
#SBATCH --error=stage_d_%j.err

set -uo pipefail
IFS=: read -r -a CFGS <<< "${SD_CONFIGS:?}"
IFS=: read -r -a ARMS <<< "${SD_ARMS:?}"
SEED="${SD_SEED:?}"
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-fedhello}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh
assert_gpu_model "${GPU_TYPE:-}"
python scripts/stage_d/plan.py --check-b4 || exit 3
N=${#CFGS[@]}
echo "== Stage D job $SLURM_JOB_ID (planner job ${SD_JOB:-?}): seed $SEED, ${ARMS[*]} on $SLURMD_NODENAME, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
ACC_CFG=accelerate_single_gpu.yaml
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }
OUT="log/stage_d_${SLURM_JOB_ID}"
mkdir -p "$OUT"
for i in "${!CFGS[@]}"; do
  [ -f "config/${CFGS[$i]}" ] || { echo "!! missing config/${CFGS[$i]}"; exit 2; }
done
export FEDPRISM_PACK_N=$N OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / N ))
for i in "${!CFGS[@]}"; do
  a="${ARMS[$i]}"
  (
    T0=$(date +%s)
    FEDPRISM_RUN_TAG="sd${SD_JOB:-x}_${SLURM_JOB_ID}_${a}" accelerate launch --config_file "$ACC_CFG" main.py \
      --config_name "${CFGS[$i]}" --seed "$SEED" > "$OUT/${a}.out" 2> "$OUT/${a}.err"
    printf '%s\t%s\t%s\t%s\n' "$a" "${CFGS[$i]}" "$?" "$(( $(date +%s) - T0 ))" >> "$OUT/exit.tsv"
  ) &
done
wait
echo "== exit codes (arm, config, code, seconds):"
cat "$OUT/exit.tsv"
! awk -F'\t' '$3 != 0' "$OUT/exit.tsv" | grep -q .
