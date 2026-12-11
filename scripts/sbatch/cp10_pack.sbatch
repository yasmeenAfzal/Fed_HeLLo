#!/bin/bash
# CP-10d PACK=1: run several arms of ONE (setting, seed) group concurrently on one GPU, one process per arm.
# Submit through scripts/sbatch/submit_cp10.sh with PACK=1 (it sets partition, QOS, cpus, memory and time and
# splits a group into jobs that fit the memory guard). Environment:
#   SETTING, SEED, ARMS (colon-separated, all run in this job), GPU_TYPE, ENV_NAME (default fedhello),
#   STAGE (default 1: copy the HF cache to node-local scratch first), PER_ARM_GB (default 18.5)
# Memory guard: n_arms x PER_ARM_GB <= 0.9 x GPU memory, else the job stops before training.
# Per-arm outputs: cp10pack_<job>_<arm>.out/.err; exit codes: cp10pack_<job>_exit.tsv; job timeline:
# cp10pack_<job>_timeline.tsv (absolute timestamps). Results are linked under log/cp10_<job>_seed<k>/<setting>/<arm>.
#SBATCH --job-name=fedprism-cp10-pack
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=cp10pack_%j.out
#SBATCH --error=cp10pack_%j.err

set -uo pipefail
ENV_NAME="${ENV_NAME:-fedhello}"
SETTING="${SETTING:?}"
SEED="${SEED:?}"
IFS=: read -r -a ARM_LIST <<< "${ARMS:?}"
N=${#ARM_LIST[@]}
PER_ARM_GB="${PER_ARM_GB:-18.5}"
TL="cp10pack_${SLURM_JOB_ID}_timeline.tsv"
stamp() { printf '%s\t%s\n' "$1" "$(date +%s.%N)" >> "$TL"; }
stamp job_start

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
echo "== pack job $SLURM_JOB_ID: setting $SETTING, seed $SEED, arms ${ARM_LIST[*]} ($N), $SLURMD_NODENAME, $GPU_NAME ($TOTAL MiB)"
echo "== repo: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD)"
NEED=$(python -c "print(int($N * $PER_ARM_GB * 1024))")
LIMIT=$(( TOTAL * 9 / 10 ))
if [ "$NEED" -gt "$LIMIT" ]; then
  echo "!! memory guard: $N arms x $PER_ARM_GB GB = $NEED MiB > 90% of $TOTAL MiB; split the group (submit_cp10.sh does)"
  exit 2
fi
for a in "${ARM_LIST[@]}"; do
  [ -f "config/experiments/fedprism_cp10/${SETTING}/cp10_${a}.yaml" ] || { echo "!! missing config for $a"; exit 2; }
done
ACC_CFG=accelerate_single_gpu.yaml
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }

# Node-local staging of the Hugging Face cache (dataset, model, metric). Results do not depend on it.
if [ "${STAGE:-1}" = "1" ]; then
  LOCAL="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/fedprism_${SLURM_JOB_ID}"
  SIZE_GB=$(du -sb "$HF_HOME" 2>/dev/null | awk '{printf "%d", $1/1e9}')
  FREE_GB=$(df -B1G --output=avail "$(dirname "$LOCAL")" 2>/dev/null | tail -1 | tr -d ' ')
  if [ -n "$SIZE_GB" ] && [ -n "$FREE_GB" ] && [ "$SIZE_GB" -le 30 ] && [ "$FREE_GB" -gt $(( SIZE_GB * 2 + 5 )) ]; then
    mkdir -p "$LOCAL" && rsync -a "$HF_HOME/" "$LOCAL/hf_cache/" && export HF_HOME="$LOCAL/hf_cache" \
      && echo "== staged HF cache ($SIZE_GB GB) to $HF_HOME" || echo "!! staging failed; using the shared cache"
    trap 'rm -rf "$LOCAL"' EXIT
  else
    echo "== staging skipped (cache ${SIZE_GB:-?} GB, local free ${FREE_GB:-?} GB)"
  fi
fi
stamp stage_done

THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / N )); [ "$THREADS" -lt 1 ] && THREADS=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS FEDPRISM_PACK_N=$N
RES="log/cp10_${SLURM_JOB_ID}_seed${SEED}/${SETTING}"
mkdir -p "$RES"
PIDS=()
for i in "${!ARM_LIST[@]}"; do
  a="${ARM_LIST[$i]}"
  ( export FEDPRISM_RUN_TAG="job${SLURM_JOB_ID}_${a}_seed${SEED}" FEDPRISM_LINK="$RES/$a"
    exec accelerate launch --config_file "$ACC_CFG" --main_process_port $(( 29500 + i )) main.py \
      --config_name "experiments/fedprism_cp10/${SETTING}/cp10_${a}.yaml" --seed "$SEED" ) \
    > "cp10pack_${SLURM_JOB_ID}_${a}.out" 2> "cp10pack_${SLURM_JOB_ID}_${a}.err" &
  PIDS+=($!)
  stamp "launch_$a"
done
printf 'arm\texit\n' > "cp10pack_${SLURM_JOB_ID}_exit.tsv"
FAIL=0
for i in "${!ARM_LIST[@]}"; do
  wait "${PIDS[$i]}"; rc=$?
  printf '%s\t%s\n' "${ARM_LIST[$i]}" "$rc" >> "cp10pack_${SLURM_JOB_ID}_exit.tsv"
  stamp "done_${ARM_LIST[$i]}"
  [ "$rc" -ne 0 ] && FAIL=1
done
cat "cp10pack_${SLURM_JOB_ID}_exit.tsv"
echo "== done $(date), FAIL=$FAIL"
exit $FAIL
