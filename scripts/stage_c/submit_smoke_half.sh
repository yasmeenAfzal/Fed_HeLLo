#!/bin/bash
# CP-10d 0036: submit ONE half of the Stage C 3-round smoke (scripts/sbatch/stage_c_smoke.sbatch). You run it.
#   bash scripts/stage_c/submit_smoke_half.sh A L40S 16:00:00
#   bash scripts/stage_c/submit_smoke_half.sh B RTX6000 16:00:00
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 3 ] || { echo "usage: $0 HALF(A|B) GPU(L40S|RTX6000) TIME"; exit 2; }
export HALF="$1" GPU="$2" TIME="$3"
bash scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_c_smoke.sbatch
