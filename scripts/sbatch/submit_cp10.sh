#!/bin/bash
# Submit one (setting, seed) group of CP-10 arms to ONE exact GPU device model. You run this; it calls sbatch.
#   GPU=L40|L40S|RTX6000 SETTING=<setting> SEED=<k> ARMS=a:b:c [TIME=HH:MM:SS] [PACK=1] \
#     scripts/sbatch/submit_cp10.sh [--dry-run]
#   or: bash scripts/sbatch/submit_cp10.sh GPU=... SETTING=... SEED=... ARMS=... [TIME=...] [PACK=1] [--dry-run]
# GPU is the device MODEL, not the partition: aoraki_gpu_L40 holds both L40 and L40S nodes. Partition, QOS, memory,
# the most arms per packed job and the node pin come from scripts/sbatch/aoraki_gpu_nodes.conf (check it with
# scripts/sbatch/gpu_inventory.sh). Every job checks the device on the node and exits (code 5) on a mismatch.
#   PACK=0 (default): one array job, one task (and one GPU) per arm (cp10_arms.sbatch); ARRAY defaults to all arms.
#   PACK=1: the arms run concurrently on one GPU (cp10_pack.sbatch), at most MAX_PACK per job (memory guard
#           n x PER_ARM_GB <= 0.9 x GPU memory, and the conf file's MAX_PACK: 2 on the L40 / L40S, 3 on the RTX PRO
#           6000 since CP-10d 0052), cpus 8 and 32 GB per arm.
# TIME defaults to 03:00:00 (scripts/analysis/plan_cp10_hours.py prints measured values).
# Refuses when 0007c-or-later runs of the same (setting, seed) already exist under log/ on another device model.
# Older (NOT PAIRED) runs are ignored by this check.
# CP-10d 0051: QOS=<name> uses that QOS (must be `on` for GPU in scripts/sbatch/aoraki_qos.conf). Without it, the
# QOS of each sbatch call is the round-robin of aoraki_qos.conf (in proportion to MaxJobsPU, 2:1 on RTX6000) at
# index QOS_INDEX (default 0) + the call's number in this invocation; the nodes.conf QOS if the model has no `on` QOS.
set -euo pipefail
# CP-10d 0037: settings may also come as arguments, so that a submit file's lines all read
#   bash scripts/sbatch/submit_cp10.sh GPU=L40S SETTING=k5 SEED=3 ARMS=a:b TIME=07:00:00 PACK=1 [--dry-run]
ARGS_REST=()
for x in "$@"; do
  case "$x" in
    GPU=*|SETTING=*|SEED=*|ARMS=*|TIME=*|PACK=*|ARRAY=*|PER_ARM_GB=*|QOS=*|QOS_INDEX=*) export "${x?}" ;;
    *) ARGS_REST+=("$x") ;;
  esac
done
set -- ${ARGS_REST[@]+"${ARGS_REST[@]}"}
: "${GPU:?set GPU=L40, L40S or RTX6000}" "${SETTING:?}" "${SEED:?}" "${ARMS:?colon-separated arm names}"
TIME="${TIME:-03:00:00}"
PACK="${PACK:-0}"
PER_ARM_GB="${PER_ARM_GB:-18.5}"
source "$(dirname "$0")/aoraki_gpus.sh"
gpu_conf "$GPU" || exit 2
if [ -n "${QOS:-}" ]; then qos_on "$GPU" "$QOS" || exit 2; fi
NCALL=0
pick_qos() {   # CP-10d 0051: sets Q for the next sbatch call
  if [ -n "${QOS:-}" ]; then Q="$QOS"; else Q=$(qos_pick "$GPU" $(( ${QOS_INDEX:-0} + NCALL ))); Q="${Q:-$GPU_QOS}"; fi
  NCALL=$(( NCALL + 1 ))
}
EXISTING=$(python scripts/analysis/gpu_of_group.py "$SETTING" "$SEED" log/ 2>/dev/null || true)
if [ -n "$EXISTING" ]; then
  echo "existing 0007c+ runs of ($SETTING, seed $SEED) ran on: $(echo $EXISTING)"
  if echo "$EXISTING" | grep -qvx "$GPU"; then
    echo "!! refusing: this group already has runs on another device model; use GPU=$(echo "$EXISTING" | head -1)"
    echo "!! or re-run the whole group"
    exit 3
  fi
fi
IFS=: read -r -a A <<< "$ARMS"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
run() { echo "$*"; [ "$DRY" = "1" ] || "$@"; }
if [ "$PACK" = "1" ]; then
  MAXN=$(python -c "print(max(1, min($GPU_MAX_PACK, int(0.9 * $GPU_MEM_MIB // ($PER_ARM_GB * 1024)))))")
  for ((s = 0; s < ${#A[@]}; s += MAXN)); do
    CHUNK=$(IFS=:; echo "${A[*]:s:MAXN}")
    n=$(awk -F: '{print NF}' <<< "$CHUNK")
    pick_qos
    run sbatch --partition="$GPU_PART" --qos="$Q" ${GPU_PIN[@]+"${GPU_PIN[@]}"} --time="$TIME" \
      --cpus-per-task=$(( 8 * n )) --mem=$(( 32 * n ))G \
      --export=ALL,SETTING="$SETTING",SEED="$SEED",GPU_TYPE="$GPU",ARMS="$CHUNK",PER_ARM_GB="$PER_ARM_GB" \
      scripts/sbatch/cp10_pack.sbatch
  done
else
  ARRAY="${ARRAY:-0-$(( ${#A[@]} - 1 ))}"
  pick_qos
  run sbatch --partition="$GPU_PART" --qos="$Q" ${GPU_PIN[@]+"${GPU_PIN[@]}"} --time="$TIME" --array="$ARRAY" \
    --export=ALL,SETTING="$SETTING",SEED="$SEED",GPU_TYPE="$GPU",ARMS="$ARMS" scripts/sbatch/cp10_arms.sbatch
fi
