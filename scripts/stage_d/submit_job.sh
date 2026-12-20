#!/bin/bash
# CP-10d 0036: submit ONE Stage D job (one line of scripts/stage_d/submit_all.sh). You run it; it calls sbatch through
# scripts/sbatch/submit_gpu.sh, pinned to the GPU model, with the given time limit.
#   bash scripts/stage_d/submit_job.sh <GPU L40S|RTX6000> <TIME> <planner job id> <seed> <configs a:b> <arms a:b>
# Refuses (submits nothing) unless B4 is final (docs/B4_RECORD.json, frozen hashes match) and every config exists.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 6 ] || { echo "usage: $0 GPU TIME JOB SEED CONFIGS ARMS"; exit 2; }
python scripts/stage_d/plan.py --check-b4 >/dev/null || { echo "!! Stage D refused: B4 is not final, or a frozen file changed (python scripts/stage_d/plan.py --check-b4)"; exit 3; }
IFS=: read -r -a C <<< "$5"
for c in "${C[@]}"; do [ -f "config/$c" ] || { echo "!! missing config/$c"; exit 2; }; done
export GPU="$1" TIME="$2" SD_JOB="$3" SD_SEED="$4" SD_CONFIGS="$5" SD_ARMS="$6"
bash scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_d_pack.sbatch
