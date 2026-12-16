#!/bin/bash
# FedHera GPU smoke (CP-10d 0025): fedhera_m1 and fedhera_m2 of the confirmation (confirm_main flags), 3 rounds,
# development seed 0, PACKED in one job (as the resubmission runs them). Not a result; the _fedhera_smoke folder is
# ignored by every analysis. Submit once per device model (you run this):
#   GPU=L40S    scripts/sbatch/submit_gpu.sh scripts/sbatch/fedhera_smoke.sbatch
#   GPU=RTX6000 scripts/sbatch/submit_gpu.sh scripts/sbatch/fedhera_smoke.sbatch
# Reports, per arm: exit code, rounds completed (3 needed), peak GPU memory of that arm's process (nvidia-smi
# --query-compute-apps, sampled every second) and seconds per round (rounds.jsonl times_s.round: all rounds, and
# rounds 1-2, i.e. without round 0's start-up); the job's peak total GPU memory. Last line: "== SMOKE PASS|FAIL".
#SBATCH --job-name=fedhera-smoke
#SBATCH --account=afzya097
#SBATCH --qos=gpu_advanced
#SBATCH --partition=aoraki_gpu_L40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=USR1@600
#SBATCH --output=fedhera_smoke_%j.out
#SBATCH --error=fedhera_smoke_%j.err

set -uo pipefail
source /projects/sciences/computing/afzya097/anaconda3/etc/profile.d/conda.sh
conda activate "${ENV_NAME:-fedhello}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HOME=/projects/sciences/computing/afzya097/hf_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$SLURM_SUBMIT_DIR"
source scripts/sbatch/aoraki_gpus.sh
assert_gpu_model "${GPU_TYPE:-}"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "== FedHera smoke job $SLURM_JOB_ID on $SLURMD_NODENAME, $GPU_NAME ($TOTAL MiB), $(date)"
echo "== repo: $(git rev-parse HEAD); peft $(python -c 'import peft; print(peft.__version__)')"
ACC_CFG=accelerate_single_gpu.yaml
[ -f "$ACC_CFG" ] || { echo "!! $ACC_CFG not found in the repo root"; exit 2; }
SETTING=_fedhera_smoke
ARMS=(fedhera_m1 fedhera_m2)
OUT="log/fedhera_smoke_${SLURM_JOB_ID}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 FEDPRISM_PACK_N=2

# memory sampler: per process (arm from the process's FEDPRISM_RUN_TAG) and total, every second
MEM="$OUT/mem.tsv"
( while true; do
    ts=$(date +%s)
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=', ' read -r pid mib; do
      tag=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^FEDPRISM_RUN_TAG=//p')
      printf '%s\t%s\t%s\n' "$ts" "${tag:-pid$pid}" "$mib"
    done >> "$MEM"
    printf '%s\tTOTAL\t%s\n' "$ts" "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" >> "$MEM"
    sleep 1
  done ) &
SMI=$!

PIDS=()
for i in "${!ARMS[@]}"; do
  a="${ARMS[$i]}"
  ( export FEDPRISM_RUN_TAG="smoke${SLURM_JOB_ID}_${a}" FEDPRISM_LINK="$OUT/$a"
    exec accelerate launch --config_file "$ACC_CFG" --main_process_port $(( 29500 + i )) main.py \
      --config_name "experiments/fedprism_cp10/${SETTING}/cp10_${a}.yaml" --seed 0 ) \
    > "$OUT/${a}.out" 2> "$OUT/${a}.err" &
  PIDS+=($!)
done
RC=()
for i in "${!ARMS[@]}"; do wait "${PIDS[$i]}"; RC+=($?); done
kill $SMI 2>/dev/null

FAIL=0
for i in "${!ARMS[@]}"; do
  a="${ARMS[$i]}"
  PEAK=$(awk -F'\t' -v t="smoke${SLURM_JOB_ID}_${a}" '$2 == t && $3 > m {m = $3} END {print m + 0}' "$MEM")
  STATS=$(python - "$OUT/$a/rounds.jsonl" <<'PY'
import json, sys
try:
    r = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
except OSError:
    r = []
s = [x['times_s']['round'] for x in r]
late = s[1:]
print(len(r), f'{sum(s) / len(s):.1f}' if s else '-', f'{sum(late) / len(late):.1f}' if late else '-')
PY
)
  read -r NR SALL SLATE <<< "$STATS"
  echo "== $a: exit ${RC[$i]}, rounds $NR/3, peak GPU memory ${PEAK} MiB (this process), s/round ${SALL} (all), ${SLATE} (rounds 1-2), $GPU_NAME"
  if [ "${RC[$i]}" -ne 0 ] || [ "$NR" != "3" ]; then
    FAIL=1
    echo "   last lines of $OUT/${a}.err:"; tail -5 "$OUT/${a}.err" | sed 's/^/   /'
  fi
done
TPEAK=$(awk -F'\t' '$2 == "TOTAL" && $3 > m {m = $3} END {print m + 0}' "$MEM")
echo "== peak total GPU memory ${TPEAK} MiB of ${TOTAL} MiB (both arms packed)"
[ "$TPEAK" -lt $(( TOTAL * 9 / 10 )) ] || { echo "!! above 90% of the card"; FAIL=1; }
if [ "$FAIL" -eq 0 ]; then echo "== SMOKE PASS"; else echo "== SMOKE FAIL"; fi
exit $FAIL
