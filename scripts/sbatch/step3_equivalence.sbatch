#!/bin/bash
# Fast-track step 3 (CP-8): the FedPRISM engine against golden Fed-HeLLo, plus the CP-1 CPU regression.
# Submit from the repo root, on branch fedprism, after restoring tests/golden/fedhello_bone_gpu_tensors.pt
# (and the cpu one) from the golden backup:
#   GPU=$(scripts/sbatch/golden_model.sh) scripts/sbatch/submit_gpu.sh scripts/sbatch/step3_equivalence.sbatch [<ENV>]
# (CP-10d 0009: pinned to the device model the GPU golden was captured on; plain sbatch still works, and the job
#  stops with exit 5 if the node's GPU is not the golden's model.)
#SBATCH --job-name=fedprism-step3-equiv
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --signal=USR1@600
#SBATCH --output=step3_equiv_%j.out
#SBATCH --error=step3_equiv_%j.err

set -uo pipefail
ENV_NAME="${1:-fedhello}"
FAIL=0
fail() { echo "!! $1 FAILED"; FAIL=1; }

source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh   # CP-10d 0009: exact device model; GPU_TYPE is set by submit_cp10.sh / submit_gpu.sh
assert_gpu_model "${GPU_TYPE:-$(bash scripts/sbatch/golden_model.sh 2>/dev/null || true)}"   # default: the golden's model
echo "== job $SLURM_JOB_ID on $SLURMD_NODENAME, $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import sys, torch, transformers, peft, accelerate, datasets, numpy, sklearn; print(sys.version.split()[0], torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, accelerate.__version__, datasets.__version__, numpy.__version__, sklearn.__version__)"

echo "== 0/6 goldens present and tensors unchanged"
for f in tests/golden/fedhello_bone_gpu.json tests/golden/fedhello_bone_cpu.json \
         tests/golden/fedhello_bone_gpu_tensors.pt tests/golden/fedhello_bone_cpu_tensors.pt; do
  [ -f "$f" ] || fail "missing $f"
done
if [ -f tests/golden/tensors.sha256 ]; then
  sha256sum -c tests/golden/tensors.sha256 || fail "golden tensor checksum"
else
  echo "tests/golden/tensors.sha256 not found; skipping the checksum"
fi

echo "== 1/6 GPU equivalence: fedprism engine, everything off, vs golden Fed-HeLLo (fp16)"
FEDPRISM_GOLDEN=gpu python -m pytest -q -s -p no:cacheprovider tests/test_equivalence.py || fail "GPU EQUIVALENCE"

echo "== 2/6 CPU equivalence (fp32, exact)"
CUDA_VISIBLE_DEVICES="" FEDPRISM_GOLDEN=cpu python -m pytest -q -s -p no:cacheprovider tests/test_equivalence.py || fail "CPU EQUIVALENCE"

echo "== 3/6 CP-1 CPU regression (Fed-HeLLo engine unchanged; this was 'Killed' on the login node)"
CUDA_VISIBLE_DEVICES="" FEDPRISM_GOLDEN=cpu python -m pytest -q -p no:cacheprovider tests/test_regression.py || fail "CPU REGRESSION"

echo "== 4/6 CP-1 GPU regression"
FEDPRISM_GOLDEN=gpu python -m pytest -q -p no:cacheprovider tests/test_regression.py || fail "GPU REGRESSION"

echo "== 5/6 CPU unit tests (maths, aggregation, Kalman, closed loop, exact freeze)"
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider tests/test_prism_math.py tests/test_prism_aggregation.py \
  tests/test_prism_kalman.py tests/test_closed_loop.py tests/test_exact_freeze.py || fail "CPU UNIT TESTS"

echo "== 6/6 GPU engine smoke test: the 4 CP-10 arms on the tiny config, 4 rounds each"
KEEP="tests/golden/step3_logs_${SLURM_JOB_ID}_run"   # *_run/ is already gitignored
FEDPRISM_KEEP_LOGS="$KEEP" python -m pytest -q -p no:cacheprovider tests/test_prism_engine.py || fail "ENGINE SMOKE TEST"
python scripts/analysis/summarise_prism_logs.py "$KEEP" || true

echo "== done $(date), FAIL=$FAIL"
exit $FAIL
