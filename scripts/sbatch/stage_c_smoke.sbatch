#!/bin/bash
# CP-10d 0034 Stage C smoke: every arm of every dataset's MAIN setting, 3 rounds, real data and models
# (scripts/stage_c/smoke.py). Half A runs on an L40S, half B on an RTX PRO 6000; submit both with
#   scripts/stage_c/submit_smoke.sh            (you run it; it calls submit_gpu.sh twice)
# Environment: HALF (A|B, required), GPU_TYPE (set by submit_gpu.sh), DATASETS (optional, comma list), SMOKE_ONLY
#   (optional, ds:arm,ds:arm: only these runs, for resubmitting failed ones),
#   PACK (arms run concurrently, default GPU_MAX_PACK from aoraki_gpu_nodes.conf), PACK_LLM (default 1 for NI / Dolly).
# Not an accuracy run; nothing here is a result. Needs scripts/stage_c/prefetch.py (login node) first.
# Time: no Stage C per-round time is measured yet, so this job's limit is a pre-measurement cap (16 h: each NI / Dolly
# arm evaluates its full test set once, in round 3); the check below prints the measured seconds per round per
# (dataset, arm, GPU), which set every later time limit (x 1.5 / x 2; scripts/stage_d/plan.py reads smoke.json).
# Output: log/stage_c_smoke_<job>/ (one .out per arm, smoke.json); last line "== SMOKE PASS" or "== SMOKE FAIL (n runs)".
#SBATCH --job-name=fedprism-stagec-smoke
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=stage_c_smoke_%j.out
#SBATCH --error=stage_c_smoke_%j.err

set -uo pipefail
HALF="${HALF:?set HALF=A or B}"
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-fedhello}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh
assert_gpu_model "${GPU_TYPE:-}"
gpu_conf "${GPU_TYPE:-L40S}" || exit 2
PACK="${PACK:-$GPU_MAX_PACK}"
PACK_LLM="${PACK_LLM:-1}"
echo "== Stage C smoke half $HALF, job $SLURM_JOB_ID on $SLURMD_NODENAME, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), pack $PACK / LLM $PACK_LLM, $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
ACC_CFG=accelerate_single_gpu.yaml
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }
OUT="log/stage_c_smoke_${SLURM_JOB_ID}"
mkdir -p "$OUT"
python scripts/stage_c/smoke.py write --check || { echo "!! smoke configs differ from the generator"; exit 2; }
TAG="smoke_${SLURM_JOB_ID}"
DS_ARG=()
[ -n "${DATASETS:-}" ] && DS_ARG=(--datasets "$DATASETS")
# CP-10d 0038: SMOKE_ONLY=ds:arm,... runs only those (scripts/stage_c/resubmit_failed_smoke.sh)
[ -n "${SMOKE_ONLY:-}" ] && DS_ARG+=(--only "$SMOKE_ONLY")
python scripts/stage_c/smoke.py plan --half "$HALF" ${DS_ARG[@]+"${DS_ARG[@]}"} > "$OUT/plan.txt" || exit 2
echo "== $(wc -l < "$OUT/plan.txt") runs in half $HALF"

run_pool() {   # $1 = concurrency, stdin = plan lines
  local n="$1" running=0 ds setting arm cfg
  while read -r ds setting arm cfg; do
    [ -n "$ds" ] || continue
    if [ "$running" -ge "$n" ]; then wait -n; running=$((running - 1)); fi
    (
      T0=$(date +%s)
      FEDPRISM_RUN_TAG="${TAG}_${arm}" FEDPRISM_PACK_N="$n" OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-16} / n )) \
        accelerate launch --config_file "$ACC_CFG" main.py --config_name "$cfg" --seed 0 \
        > "$OUT/${ds}_${arm}.out" 2> "$OUT/${ds}_${arm}.err"
      printf '%s\t%s\t%s\t%s\n' "$ds" "$arm" "$?" "$(( $(date +%s) - T0 ))" >> "$OUT/exit.tsv"
    ) &
    running=$((running + 1))
  done
  wait
}
grep -v -E '^(natural_instruction|dolly15k) ' "$OUT/plan.txt" | run_pool "$PACK"
grep -E '^(natural_instruction|dolly15k) ' "$OUT/plan.txt" | run_pool "$PACK_LLM"
echo "== exit codes (dataset, arm, code, seconds):"
cat "$OUT/exit.tsv"
python scripts/stage_c/smoke.py check --tag "$TAG" --exit "$OUT/exit.tsv" --half "$HALF" ${DS_ARG[@]+"${DS_ARG[@]}"} --json "$OUT/smoke.json"
