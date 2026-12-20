#!/bin/bash
# CP-10d 0035: the ONE submit script of the Stage D final confirmation (docs/STAGE_D.md). You run it; with --go it
# calls sbatch (through scripts/sbatch/submit_gpu.sh) once per planner job. Seeds 10-14 (secondary 500-round / LLM
# 10-12), method frozen = the recorded B4 winner, time limits = measured s/round x rounds x 2 (min 8 h, 500-round 16 h).
#   scripts/stage_d/submit_stage_d.sh [plan.py options]          # plan + the exact sbatch commands (dry run)
#   scripts/stage_d/submit_stage_d.sh --go [plan.py options]     # the same, then submits
# plan.py options: --smoke log/stage_c_smoke_*/smoke.json --runs log/ [--allow-proxy] [--blocks P,S2]
# Refuses (nothing is submitted) unless docs/B4_RECORD.json is valid (scripts/stage_d/record_b4.py), every job has a
# measured per-round time and a config, and the Stage C / Stage D config generators match the committed files.
set -euo pipefail
cd "$(dirname "$0")/../.."
GO=0
ARGS=()
for x in "$@"; do
  if [ "$x" = "--go" ]; then GO=1; else ARGS+=("$x"); fi
done
python scripts/stage_d/plan.py --check-b4 || { echo "!! Stage D refused: B4 is not final, or a frozen file changed"; exit 3; }
python scripts/stage_c/make_configs.py --check >/dev/null || { echo "!! Stage C configs differ from the generator"; exit 2; }
python scripts/stage_d/make_configs.py --check >/dev/null || { echo "!! Stage D configs differ from the generator"; exit 2; }
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "!! uncommitted changes to tracked files: commit them first (every run records its commit)"; exit 2
fi
JOBS="log/stage_d_jobs_$(date +%Y%m%d_%H%M%S).tsv"
mkdir -p log
python scripts/stage_d/plan.py --emit "$JOBS" ${ARGS[@]+"${ARGS[@]}"} || { echo "!! Stage D refused (see above)"; exit 4; }
N=0
while IFS=$'\t' read -r job gpu time seed setting configs arms blocks expected; do
  [ "$job" = "job" ] && continue
  CMD=(env GPU="$gpu" TIME="$time" SD_JOB="$job" SD_SEED="$seed" SD_CONFIGS="$configs" SD_ARMS="$arms"
       scripts/sbatch/submit_gpu.sh scripts/sbatch/stage_d_pack.sbatch)
  if [ "$GO" = "1" ]; then "${CMD[@]}"; else echo "${CMD[*]}"; fi
  N=$((N + 1))
done < "$JOBS"
if [ "$GO" = "1" ]; then echo "== submitted $N Stage D jobs (list: $JOBS)"; else echo "== dry run: $N jobs (list: $JOBS); add --go to submit"; fi
