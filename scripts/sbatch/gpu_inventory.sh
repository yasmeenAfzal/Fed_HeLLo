#!/bin/bash
# CP-10d 0009: read-only inventory of the Aoraki GPU nodes, to fill scripts/sbatch/aoraki_gpu_nodes.conf.
# Runs sinfo/sacct only (no job submission). Usage: scripts/sbatch/gpu_inventory.sh [jobid ...]
# With job ids (e.g. the CP-1 golden job 6799542) it also prints the node each job ran on.
set -uo pipefail
for p in aoraki_gpu_L40 aoraki_gpu_RTX6000; do
  echo "== $p: node, GRES, features"
  sinfo -p "$p" -N -h -o "%N %G %f" | sort -u
done
for j in "$@"; do
  echo "== job $j"
  sacct -j "$j" -X -n -o JobID,JobName%24,Partition%20,NodeList%20,Start,State
done
