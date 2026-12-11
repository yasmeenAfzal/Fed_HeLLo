#!/bin/bash
# Submit one (setting, seed) group of CP-10 arms to ONE GPU type. You run this; it calls sbatch once.
#   GPU=L40|RTX6000 SETTING=<main|budget_3_6_12|k5|r500> SEED=<k> ARRAY=<0-4 | 3 | ...> TIME=<HH:MM:SS> \
#     [ARMS=a:b:c] scripts/sbatch/submit_cp10.sh [--dry-run]       (ARRAY indexes ARMS)
# GPU types:  L40     -> --partition=aoraki_gpu_L40     --qos=gpu_advanced
#             RTX6000 -> --partition=aoraki_gpu_RTX6000 --qos=rtx6000_unlimited
# Before the first RTX6000 group, run the 2-round memory check: scripts/sbatch/cp10_memcheck.sbatch.
# It refuses when runs of the same (setting, seed) already exist under log/cp10_* on another GPU type, so the arms
# of one comparison are never split across GPU types (re-running one arm goes to the group's GPU type).
set -euo pipefail
: "${GPU:?set GPU=L40 or GPU=RTX6000}" "${SETTING:?}" "${SEED:?}" "${ARRAY:?}" "${TIME:?}"
case "$GPU" in
  L40)     PART=aoraki_gpu_L40;     QOS=gpu_advanced;      MATCH="L40" ;;
  RTX6000) PART=aoraki_gpu_RTX6000; QOS=rtx6000_unlimited; MATCH="RTX" ;;   # "NVIDIA RTXPRO 6000 Blackwell ..."
  *) echo "GPU must be L40 or RTX6000"; exit 2 ;;
esac
EXISTING=$(python scripts/analysis/gpu_of_group.py "$SETTING" "$SEED" log/cp10_* 2>/dev/null || true)
if [ -n "$EXISTING" ]; then
  echo "existing runs of ($SETTING, seed $SEED) ran on: $EXISTING"
  if echo "$EXISTING" | grep -qv "$MATCH"; then
    echo "!! refusing: this group already has runs on another GPU type; use that type or re-run the whole group"
    exit 3
  fi
fi
CMD=(sbatch --partition="$PART" --qos="$QOS" --time="$TIME" --array="$ARRAY"
     --export=ALL,SETTING="$SETTING",SEED="$SEED",GPU_TYPE="$GPU"${ARMS:+,ARMS=$ARMS} scripts/sbatch/cp10_arms.sbatch)
echo "${CMD[*]}"
[ "${1:-}" = "--dry-run" ] || "${CMD[@]}"
