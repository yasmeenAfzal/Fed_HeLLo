# Sourced by submit_cp10.sh and the sbatch scripts (CP-10d 0009). Exact GPU device models on Aoraki.
#   gpu_model_of_name "<cuda device name>"  -> L40S | L40 | RTX6000 | the name itself
#   gpu_conf <MODEL>                        -> sets GPU_PART GPU_QOS GPU_MEM_MIB GPU_MAX_PACK GPU_PIN (array)
#   assert_gpu_model <MODEL>                -> on a node: exit 5 unless the visible GPU is that model
AORAKI_GPU_CONF="${AORAKI_GPU_CONF:-$(dirname "${BASH_SOURCE[0]}")/aoraki_gpu_nodes.conf}"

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
