# Sourced by submit_cp10.sh and the sbatch scripts (CP-10d 0009). Exact GPU device models on Aoraki.
#   gpu_model_of_name "<cuda device name>"  -> L40S | L40 | RTX6000 | the name itself
#   gpu_conf <MODEL>                        -> sets GPU_PART GPU_QOS GPU_MEM_MIB GPU_MAX_PACK GPU_PIN (array)
#   assert_gpu_model <MODEL>                -> on a node: exit 5 unless the visible GPU is that model
#   qos_on <MODEL> <QOS>                    -> 0 if the QOS is `on` for the model in aoraki_qos.conf (CP-10d 0051)
#   qos_pick <MODEL> <k>                    -> the QOS of the k-th job (0-based): round-robin over the model's `on`
#                                              QOS weighted by MAX_JOBS (as plan.qos_cycle); empty if none listed
AORAKI_GPU_CONF="${AORAKI_GPU_CONF:-$(dirname "${BASH_SOURCE[0]}")/aoraki_gpu_nodes.conf}"
AORAKI_QOS_CONF="${AORAKI_QOS_CONF:-$(dirname "${BASH_SOURCE[0]}")/aoraki_qos.conf}"

gpu_model_of_name() {
  local n
  n=$(echo "$1" | tr '[:lower:]' '[:upper:]' | tr -d ' ')
  case "$n" in
    *L40S*) echo L40S ;;
    *L40*) echo L40 ;;
    *RTXPRO6000*|*RTX6000*) echo RTX6000 ;;
    *) echo "$1" ;;
  esac
}

gpu_conf() {
  local line
  line=$(grep -E "^$1[[:space:]]" "$AORAKI_GPU_CONF" | head -1)
  [ -n "$line" ] || { echo "!! GPU model '$1' not in $AORAKI_GPU_CONF (use L40, L40S or RTX6000)" >&2; return 2; }
  read -r _ GPU_PART GPU_QOS GPU_MEM_MIB GPU_MAX_PACK rest <<< "$line"
  GPU_PIN=()
  [ -n "${rest:-}" ] && read -r -a GPU_PIN <<< "$rest"
  return 0
}

qos_on() {
  if ! grep -Eq "^$1[[:space:]]+$2[[:space:]]+[1-9][0-9]*[[:space:]]+on[[:space:]]*$" "$AORAKI_QOS_CONF"; then
    echo "!! QOS '$2' is not on for $1 in $AORAKI_QOS_CONF: nothing submitted" >&2
    return 2
  fi
}

qos_pick() {
  awk -v m="$1" -v k="$2" 'BEGIN { n = 0; t = 0 } $1 == m && $4 == "on" && $3 > 0 && $0 !~ /^[[:space:]]*#/ { q[n] = $2; w[n] = $3; t += $3; n++ }
    END { if (!n) exit; for (s = 0; s <= k; s++) { b = 0; for (i = 0; i < n; i++) { c[i] += w[i]; if (c[i] > c[b]) b = i }
          c[b] -= t }; print q[b] }' "$AORAKI_QOS_CONF"
}

assert_gpu_model() {
  local want="$1" name got
  [ -n "$want" ] || return 0
  name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  got=$(gpu_model_of_name "$name")
  if [ "$got" != "$want" ]; then
    echo "!! GPU model check: wanted $want, node ${SLURMD_NODENAME:-?} has '$name' ($got). Fix the pin in"
    echo "!! scripts/sbatch/aoraki_gpu_nodes.conf; stopping before any training."
    exit 5
  fi
  echo "== GPU model check: $got ('$name') on ${SLURMD_NODENAME:-?}: OK"
}
