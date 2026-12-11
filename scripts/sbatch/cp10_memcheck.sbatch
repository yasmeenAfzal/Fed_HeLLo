#!/bin/bash
# 2-round GPU memory check before using a GPU type (aoraki_gpu_RTX6000 nodes: RTX PRO 6000 Blackwell, 96 GB;
# L40S: 48 GB).
# Task 0: main/fedhello with the FIM pass forced into round 1 (the heaviest step: per-sample backward passes).
# Task 1: main/fedprism (PRISM allocation, Kalman). Settings change the round count or budgets, not the peak.
# Submit (you run this):
#   GPU=RTX6000 scripts/sbatch/submit_gpu.sh scripts/sbatch/cp10_memcheck.sbatch    (GPU = L40, L40S or RTX6000)
# Passes when every task finishes both rounds and the peak used memory stays under 90% of the card.
#SBATCH --job-name=fedprism-memcheck
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-1
#SBATCH --signal=USR1@600
#SBATCH --output=memcheck_%A_%a.out
#SBATCH --error=memcheck_%A_%a.err

set -uo pipefail
ENV_NAME="${ENV_NAME:-fedhello}"
ARMS=(fedhello fedprism)
ARM="${ARMS[$SLURM_ARRAY_TASK_ID]}"

source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh   # CP-10d 0009: exact device model; GPU_TYPE is set by submit_cp10.sh / submit_gpu.sh
assert_gpu_model "${GPU_TYPE:-}"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "== memcheck $ARM on $SLURMD_NODENAME, partition $SLURM_JOB_PARTITION, GPU $GPU_NAME ($TOTAL MiB), $(date)"
ACC_CFG=accelerate_single_gpu.yaml
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }

# Temporary 2-round config, removed at the end (FIM forced at round 1 for fedhello).
TMP="config/experiments/fedprism_cp10/_memcheck_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.yaml"
printf "_base_ : ['./main/cp10_%s.yaml']\nround: 2\nfim_prior_epoch: 1\nfim_every_iter: 1\n" "$ARM" > "$TMP"
MEMLOG="memcheck_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_mem.csv"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$MEMLOG" &
SMI=$!
export FEDPRISM_RUN_TAG="memcheck${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
accelerate launch --config_file "$ACC_CFG" main.py --config_name "${TMP#config/}" --seed 0
RC=$?
kill $SMI 2>/dev/null
rm -f "$TMP"
PEAK=$(sort -n "$MEMLOG" | tail -1)
ROUNDS=$(grep -c '^\[PRISM\] r=' "memcheck_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out")
echo "== $ARM: exit $RC, rounds completed $ROUNDS/2, peak used ${PEAK} MiB of ${TOTAL} MiB on $GPU_NAME (sampled every 2 s)"
if [ "$RC" -eq 0 ] && [ "$ROUNDS" -eq 2 ] && [ "$PEAK" -lt $(( TOTAL * 9 / 10 )) ]; then
  echo "== MEMCHECK PASS"
else
  echo "== MEMCHECK FAIL"; exit 1
fi
