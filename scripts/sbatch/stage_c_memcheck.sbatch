#!/bin/bash
# CP-10d 0031 Stage C memory check (scripts/resources/profile_stage_c.py, docs/STAGE_C.md): peak GPU memory of the
# heaviest steps of LEDGAR, DomainNet-121, Natural Instructions and Dolly-15k on the real data and models (3 local
# steps per training configuration at the paper batch sizes, the longest examples; causal FIM; greedy generation of the
# longest test prompts). Not an accuracy run. Needs scripts/data/prepare_stage_c.py done first (login node).
# Submit once per device model (you run these):
#   GPU=L40S    scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_c_memcheck.sbatch
#   GPU=RTX6000 scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_c_memcheck.sbatch
# Time: data loading / tokenising dominates (no measurement yet): 2 h limit, cut to measured x 1.5 for any rerun.
# Output: log/stage_c_memcheck_<job>/profile.json and the table in stage_c_memcheck_<job>.out.
# Last line: "== MEMCHECK PASS|FAIL" (FAIL = a step did not fit or ran out of memory on this GPU).
#SBATCH --job-name=fedprism-stagec-mem
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=stage_c_memcheck_%j.out
#SBATCH --error=stage_c_memcheck_%j.err

set -uo pipefail
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-fedhello}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh
assert_gpu_model "${GPU_TYPE:-}"
echo "== Stage C memcheck job $SLURM_JOB_ID on $SLURMD_NODENAME, $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1), $(date)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
git status --short
ACC_CFG=accelerate_single_gpu.yaml
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }
OUT="log/stage_c_memcheck_${SLURM_JOB_ID}"
mkdir -p "$OUT"
T0=$(date +%s)
accelerate launch --config_file "$ACC_CFG" scripts/resources/profile_stage_c.py --out "$OUT/profile.json" --steps 3 \
  ${DATASETS:+--datasets $DATASETS}
RC=$?
echo "== profile exit $RC, $(( $(date +%s) - T0 )) s"
if [ "$RC" = "0" ] && [ -s "$OUT/profile.json" ] && ! grep -q "DOES NOT FIT\|out of memory" "stage_c_memcheck_${SLURM_JOB_ID}.out"; then
  echo "== MEMCHECK PASS ($OUT/profile.json)"
else
  echo "== MEMCHECK FAIL (see the table above)"
  exit 1
fi
