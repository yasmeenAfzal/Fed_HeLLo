#!/bin/bash
# CP-10d 0034: submit the Stage C 3-round smoke, half A on an L40S and half B on an RTX PRO 6000 (you run this; it
# calls sbatch through scripts/sbatch/submit_gpu.sh). Optional: DATASETS=ledgar,dolly15k, PACK, PACK_LLM, --dry-run.
set -euo pipefail
cd "$(dirname "$0")/../.."
for spec in A:L40S B:RTX6000; do
  HALF="${spec%%:*}" GPU="${spec##*:}" scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_c_smoke.sbatch "$@"
done
