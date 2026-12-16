#!/bin/bash
# Fast-track step 3 (CP-8): the FedPRISM engine against golden Fed-HeLLo, plus the CP-1 CPU regression.
# Submit from the repo root, on branch fedprism, after restoring tests/golden/fedhello_bone_gpu_tensors.pt
# (and the cpu one) from the golden backup:
#   GPU=$(scripts/sbatch/golden_model.sh) TIME=$(scripts/sbatch/time_from_job.sh 6799840 1.5) \
#     scripts/sbatch/submit_gpu.sh scripts/sbatch/step3_equivalence.sbatch [<ENV>]
# (CP-10d 0024: TIME = 1.5 x the elapsed time of the last passing run, job 6799840, read from sacct; the
#  #SBATCH --time below is only the fallback. The job stops within seconds, exit 3, if a golden file is missing or
#  its checksum fails; the last line of the .out is "== RESULT: PASS" or "== RESULT: FAIL (...)".)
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

T0=$SECONDS
FAILED_STAGES=()
fail() { echo "!! $1 FAILED"; FAIL=1; FAILED_STAGES+=("$1"); }
stage_time() { echo "   (elapsed $((SECONDS - T0)) s)"; }

echo "== 0/6 goldens present and tensors unchanged (fail fast: nothing else runs without them)"
MISSING=0
for f in tests/golden/fedhello_bone_gpu.json tests/golden/fedhello_bone_cpu.json \
         tests/golden/fedhello_bone_gpu_tensors.pt tests/golden/fedhello_bone_cpu_tensors.pt; do
  [ -f "$f" ] || { echo "!! missing $f (gitignored: restore it from the golden backup)"; MISSING=1; }
done
if [ "$MISSING" -eq 0 ] && [ -f tests/golden/tensors.sha256 ]; then
  sha256sum -c tests/golden/tensors.sha256 || MISSING=1
elif [ "$MISSING" -eq 0 ]; then
  echo "tests/golden/tensors.sha256 not found; skipping the checksum"
fi
if [ "$MISSING" -ne 0 ]; then
  echo "== RESULT: FAIL (goldens missing or changed; stopped before any test, $((SECONDS - T0)) s)"
  exit 3
fi

echo "== 1/6 GPU equivalence: fedprism engine, everything off, vs golden Fed-HeLLo (fp16)"
FEDPRISM_GOLDEN=gpu python -m pytest -q -s -p no:cacheprovider tests/test_equivalence.py || fail "GPU EQUIVALENCE"
stage_time

echo "== 2/6 CPU equivalence (fp32, exact)"
CUDA_VISIBLE_DEVICES="" FEDPRISM_GOLDEN=cpu python -m pytest -q -s -p no:cacheprovider tests/test_equivalence.py || fail "CPU EQUIVALENCE"
stage_time

echo "== 3/6 CP-1 CPU regression (Fed-HeLLo engine unchanged; this was 'Killed' on the login node)"
CUDA_VISIBLE_DEVICES="" FEDPRISM_GOLDEN=cpu python -m pytest -q -p no:cacheprovider tests/test_regression.py || fail "CPU REGRESSION"
stage_time

echo "== 4/6 CP-1 GPU regression"
FEDPRISM_GOLDEN=gpu python -m pytest -q -p no:cacheprovider tests/test_regression.py || fail "GPU REGRESSION"
stage_time

echo "== 5/6 CPU unit tests (maths, aggregation, Kalman, closed loop, exact freeze)"
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider tests/test_prism_math.py tests/test_prism_aggregation.py \
  tests/test_prism_kalman.py tests/test_closed_loop.py tests/test_exact_freeze.py || fail "CPU UNIT TESTS"
stage_time

echo "== 6/6 GPU engine smoke test: the 4 CP-10 arms on the tiny config, 4 rounds each"
KEEP="tests/golden/step3_logs_${SLURM_JOB_ID}_run"   # *_run/ is already gitignored
FEDPRISM_KEEP_LOGS="$KEEP" python -m pytest -q -p no:cacheprovider tests/test_prism_engine.py || fail "ENGINE SMOKE TEST"
stage_time
python scripts/analysis/summarise_prism_logs.py "$KEEP" || true

echo "== done $(date), FAIL=$FAIL, total $((SECONDS - T0)) s"
if [ "$FAIL" -eq 0 ]; then echo "== RESULT: PASS"; else echo "== RESULT: FAIL (${FAILED_STAGES[*]})"; fi
exit $FAIL
