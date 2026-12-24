#!/bin/bash
# CP-10d 0009: submit any single-GPU sbatch script pinned to ONE exact device model. You run this; it calls sbatch.
#   GPU=L40|L40S|RTX6000 [TIME=HH:MM:SS] scripts/sbatch/submit_gpu.sh <script.sbatch> [script args ...] [--dry-run as LAST arg]
# TIME (optional, CP-10d 0024) overrides the script's #SBATCH --time, e.g. TIME=$(scripts/sbatch/time_from_job.sh <job>).
# Examples:
#   GPU=L40S    scripts/sbatch/submit_gpu.sh scripts/sbatch/cp10_guard.sbatch
#   GPU=RTX6000 scripts/sbatch/submit_gpu.sh scripts/sbatch/cp10_memcheck.sbatch
#   GPU=$(scripts/sbatch/golden_model.sh) scripts/sbatch/submit_gpu.sh scripts/sbatch/step3_equivalence.sbatch
# Partition, QOS and node pin come from scripts/sbatch/aoraki_gpu_nodes.conf; the job checks the device on the node.
# CP-10d 0051: QOS=<name> overrides the QOS; it must be `on` for GPU in scripts/sbatch/aoraki_qos.conf (else exit 2).
set -euo pipefail
: "${GPU:?set GPU=L40, L40S or RTX6000}"
SCRIPT="${1:?sbatch script}"; shift
DRY=0
if [ "${!#:-}" = "--dry-run" ] && [ $# -gt 0 ]; then DRY=1; set -- "${@:1:$(($# - 1))}"; fi
source "$(dirname "$0")/aoraki_gpus.sh"
gpu_conf "$GPU" || exit 2
if [ -n "${QOS:-}" ]; then
  qos_on "$GPU" "$QOS" || exit 2
  GPU_QOS="$QOS"
fi
TIME_ARG=()
[ -n "${TIME:-}" ] && TIME_ARG=(--time="$TIME")
CMD=(sbatch --partition="$GPU_PART" --qos="$GPU_QOS" ${GPU_PIN[@]+"${GPU_PIN[@]}"} ${TIME_ARG[@]+"${TIME_ARG[@]}"} --export=ALL,GPU_TYPE="$GPU" "$SCRIPT" "$@")
echo "${CMD[*]}"
[ "$DRY" = "1" ] || "${CMD[@]}"
