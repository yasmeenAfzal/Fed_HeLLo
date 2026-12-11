#!/bin/bash
# CP-10d 0009: print the device model (L40, L40S, RTX6000) the GPU golden was captured on, from the golden itself
# (tests/golden/fedhello_bone_gpu.json, meta.gpu_name). Exit 2 if the golden or the name is missing.
set -euo pipefail
G="${1:-tests/golden/fedhello_bone_gpu.json}"
[ -f "$G" ] || { echo "!! $G not found" >&2; exit 2; }
NAME=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['meta'].get('gpu_name') or '')" "$G")
[ -n "$NAME" ] || { echo "!! no gpu_name in $G" >&2; exit 2; }
source "$(dirname "$0")/aoraki_gpus.sh"
echo "golden $G: '$NAME'" >&2
gpu_model_of_name "$NAME"
