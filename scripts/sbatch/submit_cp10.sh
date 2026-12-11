#!/bin/bash
# Submit one (setting, seed) group of CP-10 arms to ONE GPU type. You run this; it calls sbatch.
#   GPU=L40|RTX6000 SETTING=<setting> SEED=<k> ARMS=a:b:c [TIME=HH:MM:SS] [PACK=1] \
#     scripts/sbatch/submit_cp10.sh [--dry-run]
#   PACK=0 (default): one array job, one task (and one GPU) per arm (cp10_arms.sbatch); ARRAY defaults to all arms.
#   PACK=1: the arms run concurrently on one GPU (cp10_pack.sbatch), split into as many jobs as the memory guard
#           needs (n_arms x 18.5 GB <= 0.9 x GPU memory: L40S 48 GB -> 2 arms per job, RTX PRO 6000 96 GB -> 4),
#           all on the same GPU type; cpus 8 and memory 32 GB per arm.
# GPU types:  L40     -> --partition=aoraki_gpu_L40     --qos=gpu_advanced
#             RTX6000 -> --partition=aoraki_gpu_RTX6000 --qos=rtx6000_unlimited  (RTX PRO 6000 Blackwell, 96 GB)
# TIME defaults to 03:00:00 (scripts/analysis/plan_cp10_hours.py prints measured values).
# Refuses when runs of the same (setting, seed) already exist under log/ on another GPU type, so the arms of one
# comparison are never split across GPU types (re-running one arm goes to the group's GPU type).
set -euo pipefail
: "${GPU:?set GPU=L40 or GPU=RTX6000}" "${SETTING:?}" "${SEED:?}" "${ARMS:?colon-separated arm names}"
TIME="${TIME:-03:00:00}"
PACK="${PACK:-0}"
PER_ARM_GB="${PER_ARM_GB:-18.5}"
case "$GPU" in
  L40)     PART=aoraki_gpu_L40;     QOS=gpu_advanced;      MATCH="L40"; MEM_MIB=46068 ;;
  RTX6000) PART=aoraki_gpu_RTX6000; QOS=rtx6000_unlimited; MATCH="RTX"; MEM_MIB=97887 ;;
  *) echo "GPU must be L40 or RTX6000"; exit 2 ;;
esac
EXISTING=$(python scripts/analysis/gpu_of_group.py "$SETTING" "$SEED" log/ 2>/dev/null || true)
if [ -n "$EXISTING" ]; then
  echo "existing runs of ($SETTING, seed $SEED) ran on: $EXISTING"
  if echo "$EXISTING" | grep -qv "$MATCH"; then
    echo "!! refusing: this group already has runs on another GPU type; use that type or re-run the whole group"
    exit 3
  fi
fi
IFS=: read -r -a A <<< "$ARMS"
run() { echo "$*"; [ "${DRY:-0}" = "1" ] || "$@"; }
[ "${1:-}" = "--dry-run" ] && DRY=1
if [ "$PACK" = "1" ]; then
  MAXN=$(python -c "print(max(1, int(0.9 * $MEM_MIB // ($PER_ARM_GB * 1024))))")
  for ((s = 0; s < ${#A[@]}; s += MAXN)); do
    CHUNK=$(IFS=:; echo "${A[*]:s:MAXN}")
    n=$(awk -F: '{print NF}' <<< "$CHUNK")
    run sbatch --partition="$PART" --qos="$QOS" --time="$TIME" --cpus-per-task=$(( 8 * n )) --mem=$(( 32 * n ))G \
      --export=ALL,SETTING="$SETTING",SEED="$SEED",GPU_TYPE="$GPU",ARMS="$CHUNK",PER_ARM_GB="$PER_ARM_GB" \
      scripts/sbatch/cp10_pack.sbatch
  done
else
  ARRAY="${ARRAY:-0-$(( ${#A[@]} - 1 ))}"
  run sbatch --partition="$PART" --qos="$QOS" --time="$TIME" --array="$ARRAY" \
    --export=ALL,SETTING="$SETTING",SEED="$SEED",GPU_TYPE="$GPU",ARMS="$ARMS" scripts/sbatch/cp10_arms.sbatch
fi
