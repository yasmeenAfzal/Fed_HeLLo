#!/bin/bash
# CP-10d 0052 stage 0 (docs/SWEEP_D.md amendment 2026-12-24): GPU profile of the new candidates against FedHera M2,
# writes log/profile_0052.json (scripts/analysis/profile_0052.py). Submit with
#   bash submit_profile_0052.sh        (written by: python scripts/analysis/pipeline_0052.py profile-submit)
# which is: GPU=RTX6000 QOS=rtx6000_unlimited TIME=01:00:00 bash scripts/sbatch/submit_gpu.sh scripts/sbatch/profile_0052.sbatch
#SBATCH --job-name=fedprism-profile-0052
#SBATCH --account=afzya097
#SBATCH --qos=rtx6000_unlimited
#SBATCH --partition=aoraki_gpu_RTX6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=profile0052_%j.out
#SBATCH --error=profile0052_%j.err

set -uo pipefail
ENV_NAME="${ENV_NAME:-fedhello}"
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh
assert_gpu_model "${GPU_TYPE:-}"
[ -f accelerate_single_gpu.yaml ] || { echo "!! accelerate_single_gpu.yaml not found in the repo root"; exit 2; }
echo "== profile job $SLURM_JOB_ID on $SLURMD_NODENAME: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
# 52 min of runs, then the json is final; a run not started by then is recorded as not run (it fails the gate)
python scripts/analysis/profile_0052.py run --out log/profile_0052.json --deadline-min 52
rc=$?
python scripts/analysis/pipeline_0052.py profile-check log/profile_0052.json
exit $rc
