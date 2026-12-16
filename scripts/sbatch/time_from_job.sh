#!/bin/bash
# CP-10d 0024: a Slurm time limit from a measured run: factor x the elapsed time of <job> (sacct), rounded UP to the
# minute, printed as HH:MM:SS. Refuses (exit 2) unless that job COMPLETED, so a limit is never derived from a run
# that failed or timed out.
#   scripts/sbatch/time_from_job.sh <job id> [factor, default 1.5]
set -euo pipefail
JOB="${1:?job id}"; F="${2:-1.5}"
LINE=$(sacct -j "$JOB" -X -n -P -o State,Elapsed | head -1)
STATE="${LINE%%|*}"; ELAPSED="${LINE##*|}"
[ "$STATE" = "COMPLETED" ] || { echo "!! job $JOB state '$STATE' (elapsed '$ELAPSED'): not a completed run" >&2; exit 2; }
python3 - "$ELAPSED" "$F" <<'PY'
import math, sys
e, f = sys.argv[1], float(sys.argv[2])
d, _, hms = e.rpartition('-')
p = [int(x) for x in hms.split(':')]
while len(p) < 3:
    p.insert(0, 0)
sec = (int(d) if d else 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2]
m = math.ceil(sec * f / 60)
print(f'{m // 60:02d}:{m % 60:02d}:00')
sys.stderr.write(f'job elapsed {e} ({sec} s) x {f} -> {m} min\n')
PY
