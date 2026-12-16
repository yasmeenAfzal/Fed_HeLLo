#!/bin/bash
# Code validation V1-V8 of FedPRISM (S2, frozen) before the confirmation runs: docs/VALIDATION.md. One GPU, one job.
# Development seed 0 only: no confirmation seed (5-9) is used, nothing here is a result. You submit it:
#   GPU=L40S    scripts/sbatch/submit_gpu.sh scripts/sbatch/validation.sbatch
# and, for the second device model (V6c and V7 only, about half the time):
#   GPU=RTX6000 STAGES=det scripts/sbatch/submit_gpu.sh scripts/sbatch/validation.sbatch
# The bit-exact Fed-HeLLo equivalence (V5a) runs on the golden's device model with the existing job:
#   GPU=$(scripts/sbatch/golden_model.sh) scripts/sbatch/submit_gpu.sh scripts/sbatch/step3_equivalence.sbatch
# STAGES (comma list, default all): v1 dump det orig split logs v8
#   v1    V1 estimator Monte Carlo, 100k draws (CPU)
#   dump  V3/V4/V5: 12 rounds of S2 on confirm_main with every server step dumped; reference, replay, invariants
#   det   V7 and V6c: the same 5-round run twice (must be bit-identical) and once with no evaluation (same training)
#   orig  V8: 2 rounds of the original Fed-HeLLo engine (run_meta.json records seed and GPU)
#   split V6b: data split and FIM / hold-out leakage on the real CIFAR-100 (CPU)
#   logs  V4 replay and V6a fairness on the existing development runs in log/ (CPU)
#   v8    V8 git diff against c9cdb5e (CPU)
# Everything is written under log/validation_<job id>/; the summary is validation_<job id>.out.
#SBATCH --job-name=fedprism-validation
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=validation_%j.out
#SBATCH --error=validation_%j.err

set -uo pipefail
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-fedhello}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh
assert_gpu_model "${GPU_TYPE:-L40S}"
STAGES="${STAGES:-v1,dump,det,orig,split,logs,v8}"
has() { [[ ",$STAGES," == *",$1,"* ]]; }
FAIL=0
fail() { echo "!! $1 FAILED"; FAIL=1; }
ACC_CFG=accelerate_single_gpu.yaml
OUT="log/validation_${SLURM_JOB_ID}"
VCFG=experiments/fedprism_cp10/_validation
mkdir -p "$OUT"
echo "== validation job $SLURM_JOB_ID on $SLURMD_NODENAME, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD); stages: $STAGES"
git status --short

run() {   # run <tag> <config> [env ...]: one training run, linked as $OUT/<tag>
  local tag="$1" cfg="$2"; shift 2
  env "$@" FEDPRISM_RUN_TAG="val_${tag}_${SLURM_JOB_ID}" FEDPRISM_LINK="$OUT/$tag" FEDPRISM_PACK_N=1 \
    accelerate launch --config_file "$ACC_CFG" main.py --config_name "$VCFG/$cfg" --seed 0 > "$OUT/${tag}.out" 2>&1
}

if has v1; then
  echo "== V1 estimator maths (Monte Carlo, 100k draws, CPU)"
  CUDA_VISIBLE_DEVICES="" python scripts/validation/v1_estimators.py --draws 100000 --seed 0 | tee "$OUT/v1.txt" \
    || fail "V1"
  CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider tests/test_validation_v2.py tests/test_validation_v3.py \
    tests/test_validation_v4_v8.py || fail "V2-V8 CPU tests"
fi

if has dump; then
  echo "== V3/V4/V5: FedPRISM S2, confirm_main, seed 0, 12 rounds, every server step dumped"
  run dump cp10_fedprism_dump.yaml FEDPRISM_DUMP_DIR="$OUT/dumps" FEDPRISM_DUMP_ROUNDS=0,1,2,3,4,5,6,7,8,9,10,11 \
    || fail "dump run"
  python scripts/validation/v3_compare.py "$OUT/dumps" --tol 1e-6 | tee "$OUT/v3.txt" | tail -5; [ "${PIPESTATUS[0]}" -eq 0 ] || fail "V3"
  python scripts/validation/v4_replay.py --run-dir "$OUT/dump" | tee "$OUT/v4_dump.txt" || fail "V4 (dump run)"
  python scripts/validation/v5_invariants.py "$OUT/dumps" "$OUT/dump" | tee "$OUT/v5.txt" || fail "V5"
fi

if has det; then
  echo "== V7 determinism and V6c evaluation isolation: 5 rounds x 3 (A, A again, A without evaluation)"
  run detA cp10_fedprism_det.yaml || fail "det run A"
  run detB cp10_fedprism_det.yaml || fail "det run B"
  run noeval cp10_fedprism_noeval.yaml || fail "no-eval run"
  python scripts/validation/v7_determinism.py "$OUT/detA" "$OUT/detB" | tee "$OUT/v7.txt" || fail "V7"
  python scripts/validation/v7_determinism.py "$OUT/detA" "$OUT/noeval" | tee "$OUT/v6c.txt" || fail "V6c"
  echo "   cross-model comparison (after the RTX6000 job): python scripts/validation/v7_determinism.py $OUT/detA <other job's detA> --report"
fi

if has orig; then
  echo "== V8: original Fed-HeLLo engine, 2 rounds"
  run orig cp10_fedhello_original.yaml || fail "original run"
  cat "$OUT/orig/run_meta.json" 2>/dev/null
  grep -E "^t +[0-9]+:" "$OUT/orig/exp_log.txt" 2>/dev/null | head -3
fi

if has split; then
  echo "== V6b data split and leakage (real CIFAR-100, CPU)"
  CUDA_VISIBLE_DEVICES="" python scripts/validation/v6_split.py \
    --settings confirm_main confirm_budget_3_6_12 confirm_k5 confirm_r500 --seeds 5 6 7 8 9 \
    --dev main budget_3_6_12 k5 --dev-seeds 0 1 2 3 4 \
    2>"$OUT/v6_split.err" | grep -v "smp =>\|=> .* shares\|train split size\|train classes" | tee "$OUT/v6_split.txt" \
    ; [ "${PIPESTATUS[0]}" -eq 0 ] || fail "V6b"
fi

if has logs; then
  echo "== V4 log replay on the existing development runs of S2 (log/)"
  python scripts/validation/v4_replay.py log/ --arms fedprism_s2 --settings main budget_3_6_12 k5 r500 \
    | tee "$OUT/v4_logs.txt" | tail -25; [ "${PIPESTATUS[0]}" -eq 0 ] || fail "V4 (existing runs)"
  echo "== V6a fairness of the existing development groups (log/)"
  python scripts/validation/v6_fairness.py log/ --settings main budget_3_6_12 k5 r500 | tee "$OUT/v6a_logs.txt" | tail -30 \
    ; [ "${PIPESTATUS[0]}" -eq 0 ] || fail "V6a (existing runs)"
fi

if has v8; then
  echo "== V8 original code path vs c9cdb5e"
  python scripts/validation/v8_original.py --logs "$OUT/orig" | tee "$OUT/v8.txt" || fail "V8"
fi

echo "== done $(date), FAIL=$FAIL (outputs in $OUT)"
exit $FAIL
