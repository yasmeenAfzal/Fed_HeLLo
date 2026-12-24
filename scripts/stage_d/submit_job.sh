#!/bin/bash
# CP-10d 0036: submit ONE Stage D job (one line of scripts/stage_d/submit_all.sh). You run it; it calls sbatch through
# scripts/sbatch/submit_gpu.sh, pinned to the GPU model, with the given time limit.
#   bash scripts/stage_d/submit_job.sh <GPU L40S|RTX6000> <TIME> <planner job id> <seed> <configs a:b> <arms a:b> [QOS]
# CP-10d 0051: QOS (7th, optional; make_submit writes it) must be `on` for GPU in scripts/sbatch/aoraki_qos.conf;
# without it the QOS of aoraki_gpu_nodes.conf is used.
# Refuses (submits nothing) unless B4 is final (docs/B4_RECORD.json, frozen hashes match), the CP-10d 0052 records exist
# (scripts/stage_d/tuned.py --check-ready) and every config exists.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -eq 6 ] || [ $# -eq 7 ] || { echo "usage: $0 GPU TIME JOB SEED CONFIGS ARMS [QOS]"; exit 2; }
python scripts/stage_d/plan.py --check-b4 >/dev/null || { echo "!! Stage D refused: B4 is not final, or a frozen file changed (python scripts/stage_d/plan.py --check-b4)"; exit 3; }
# CP-10d 0052 (docs/STAGE_D.md amendment 2026-12-24c): only with the pipeline's records (tuned lrs, adopted method)
python scripts/stage_d/tuned.py --check-ready || { echo "!! Stage D refused: the CP-10d 0052 records are missing (python scripts/analysis/pipeline_0052.py status log/)"; exit 3; }
IFS=: read -r -a C <<< "$5"
for c in "${C[@]}"; do [ -f "config/$c" ] || { echo "!! missing config/$c"; exit 2; }; done
export GPU="$1" TIME="$2" SD_JOB="$3" SD_SEED="$4" SD_CONFIGS="$5" SD_ARMS="$6"
[ $# -eq 7 ] && export QOS="$7"
bash scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_d_pack.sbatch
