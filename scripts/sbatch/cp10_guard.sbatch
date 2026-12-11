#!/bin/bash
# Guard test for PACK=1 and the sparse evaluation schedule (patch 0007c). Must pass before PACK=1 is used for
# results. One job, one GPU, so both legs run on the same GPU type:
#   leg A: main fedprism, seed 0, 3 rounds, alone on the GPU, test every round
#   leg B: the same run packed next to a Fed-HeLLo process, sparse test evaluation
# Then tests/guard_compare.py requires train loss and global LoRA weights equal within 1e-6 in every round.
# Submit once per device MODEL you will use for results (CP-10d 0009: L40 and L40S are different models):
#   GPU=L40     scripts/sbatch/submit_gpu.sh scripts/sbatch/cp10_guard.sbatch
#   GPU=L40S    scripts/sbatch/submit_gpu.sh scripts/sbatch/cp10_guard.sbatch
#   GPU=RTX6000 scripts/sbatch/submit_gpu.sh scripts/sbatch/cp10_guard.sbatch
#SBATCH --job-name=fedprism-guard
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --signal=USR1@600
#SBATCH --output=guard_%j.out
#SBATCH --error=guard_%j.err

set -uo pipefail
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-fedhello}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh   # CP-10d 0009: exact device model; GPU_TYPE is set by submit_cp10.sh / submit_gpu.sh
assert_gpu_model "${GPU_TYPE:-}"
echo "== guard job $SLURM_JOB_ID on $SLURMD_NODENAME, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $(date)"
ACC_CFG=accelerate_single_gpu.yaml
RES="log/cp10_${SLURM_JOB_ID}_seed0/_guard"
mkdir -p "$RES"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

echo "== leg A: unpacked, every-round evaluation"
FEDPRISM_RUN_TAG="guardA_${SLURM_JOB_ID}" FEDPRISM_LINK="$RES/A" FEDPRISM_PACK_N=1 \
  accelerate launch --config_file "$ACC_CFG" main.py --config_name experiments/fedprism_cp10/_guard/cp10_fedprism_every.yaml --seed 0 \
  > "guard_${SLURM_JOB_ID}_A.out" 2>&1 || { echo "!! leg A failed"; exit 1; }

echo "== leg B: packed (fedprism + fedhello), sparse evaluation"
( FEDPRISM_RUN_TAG="guardB_${SLURM_JOB_ID}" FEDPRISM_LINK="$RES/B" FEDPRISM_PACK_N=2 exec accelerate launch \
    --config_file "$ACC_CFG" --main_process_port 29500 main.py \
    --config_name experiments/fedprism_cp10/_guard/cp10_fedprism_sparse.yaml --seed 0 ) > "guard_${SLURM_JOB_ID}_B.out" 2>&1 &
P1=$!
( FEDPRISM_RUN_TAG="guardB2_${SLURM_JOB_ID}" FEDPRISM_LINK="$RES/B2" FEDPRISM_PACK_N=2 exec accelerate launch \
    --config_file "$ACC_CFG" --main_process_port 29501 main.py \
    --config_name experiments/fedprism_cp10/_guard/cp10_fedhello_sparse.yaml --seed 0 ) > "guard_${SLURM_JOB_ID}_B2.out" 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo "leg B exits: fedprism $R1, fedhello $R2"
[ "$R1" -eq 0 ] || { echo "!! leg B failed"; exit 1; }

python tests/guard_compare.py "$RES/A" "$RES/B"
