#!/bin/bash
# CP-10d 0036: submit ONE half of the Stage C 3-round smoke (scripts/sbatch/stage_c_smoke.sbatch). You run it.
#   bash scripts/stage_c/submit_smoke_half.sh A L40S 16:00:00
#   bash scripts/stage_c/submit_smoke_half.sh B RTX6000 16:00:00
# CP-10d 0038: an optional 4th argument ds:arm,ds:arm runs only those (scripts/stage_c/resubmit_failed_smoke.sh).
# CP-10d 0040: an optional 5th argument sets PACK (runs per GPU; resubmissions use 1). An empty 4th argument ("") means
# the whole half.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 3 ] && [ $# -le 5 ] || { echo "usage: $0 HALF(A|B) GPU(L40S|RTX6000) TIME [ds:arm,...] [PACK]"; exit 2; }
export HALF="$1" GPU="$2" TIME="$3" SMOKE_ONLY="${4:-}"
if [ -n "${5:-}" ]; then
  [[ "$5" =~ ^[1-9]$ ]] || { echo "!! PACK must be 1-9, got '$5'"; exit 2; }
  export PACK="$5"
fi
[ -z "$SMOKE_ONLY" ] || python scripts/stage_c/smoke.py plan --half "$HALF" --only "$SMOKE_ONLY" > /dev/null || exit 2
# the jobs are offline: refuse unless every item they load is in the cache the jobs use
HF_HOME="${HF_HOME:-/projects/sciences/computing/afzya097/hf_cache}" python scripts/stage_c/prefetch.py \
  --offline-check-only > /dev/null || {
  echo "!! refused: Stage C data / models missing from the HF cache; run python scripts/stage_c/prefetch.py first"; exit 3; }
bash scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_c_smoke.sbatch
