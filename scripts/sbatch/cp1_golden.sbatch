#!/bin/bash
# CP-1: golden capture of the Fed-HeLLo bone engine (tiny config, seed 0) on GPU (fp16) and CPU (fp32),
# then the regression test against each new golden. Submit from the repo root, on branch fedprism:
#   sbatch scripts/sbatch/cp1_golden.sbatch            # env defaults to fedhello
#   sbatch scripts/sbatch/cp1_golden.sbatch <ENV>
#SBATCH --job-name=fedprism-cp1-golden
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=cp1_golden_%j.out
#SBATCH --error=cp1_golden_%j.err

set -euo pipefail
ENV_NAME="${1:-fedhello}"
FAIL=0

source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh   # CP-10d 0009: exact device model; GPU_TYPE is set by submit_cp10.sh / submit_gpu.sh
assert_gpu_model "${GPU_TYPE:-}"
echo "== job $SLURM_JOB_ID on $SLURMD_NODENAME, $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import sys, torch, transformers, peft, accelerate, datasets, numpy, sklearn; print(sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, accelerate.__version__, datasets.__version__, numpy.__version__, sklearn.__version__)"

echo "== 1/4 GPU capture (fp16, as accelerate_single_gpu.yaml)"
python tests/golden/capture.py --precision fp16 --out tests/golden/fedhello_bone_gpu
echo "== 2/4 GPU regression (re-run, compare)"
FEDPRISM_GOLDEN=gpu python -m pytest -q -p no:cacheprovider tests/test_regression.py || { echo "GPU REGRESSION FAILED"; FAIL=1; }

echo "== 3/4 CPU capture (fp32)"
CUDA_VISIBLE_DEVICES="" python tests/golden/capture.py --precision no --out tests/golden/fedhello_bone_cpu
echo "== 4/4 CPU regression (re-run, compare)"
CUDA_VISIBLE_DEVICES="" FEDPRISM_GOLDEN=cpu python -m pytest -q -p no:cacheprovider tests/test_regression.py || { echo "CPU REGRESSION FAILED"; FAIL=1; }

ls -la tests/golden/
echo "== done $(date), FAIL=$FAIL"
exit $FAIL
