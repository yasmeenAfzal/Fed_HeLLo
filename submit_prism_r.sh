#!/bin/bash
# CP-10d 0028: Stage B1 + B1b development runs (docs/PRISM_R.md). You run this from the repo root; it never submits
# without --go.
#   ./submit_prism_r.sh          # prints the plan (device model per group, packing, time limits, GPU hours) and the
#                                # sbatch commands, saved to prism_r_plan.txt
#   ./submit_prism_r.sh --go     # the same, then runs the printed submit_cp10.sh commands
# Groups: main and budget_3_6_12, development seeds 0-2 (validation hold-out 5000, as every development run).
# Arms: fedprism (r16, frozen S2), fedprism_r32, fedprism_r64, fedhera_m1, fedhera_m2, fedhera_prismagg_m2; only runs
# that are missing, incomplete or NOT PAIRED are planned (existing r16 / FedHera development runs are reused and fix
# the group's device model, so the new arms pair with them; groups without runs alternate L40S / RTX6000).
# Time limit = 1.5 x the measured projection (per arm, on the group's device model), at least 4 h. Arms without runs
# use the measured times of a proxy, flagged in the plan: fedprism_r32 / r64 <- fedprism (rank changes only the LoRA
# factors: +2.9% training FLOPs per sample at r 64, scripts/resources/flops.py), fedhera_prismagg_m2 <- fedhera_m2.
set -euo pipefail
cd "$(dirname "$0")"
python scripts/analysis/plan_cp10_hours.py --groups main:0,1,2 budget_3_6_12:0,1,2 \
  --arms fedprism:fedprism_r32:fedprism_r64:fedhera_m1:fedhera_m2:fedhera_prismagg_m2 --only-missing --pack \
  --per-arm --proxy fedprism_r32=fedprism fedprism_r64=fedprism fedhera_prismagg_m2=fedhera_m2 \
  --factor 1.5 --min-hours 4 --measured log/ | tee prism_r_plan.txt
mapfile -t CMDS < <(sed -n '/^== commands/,$p' prism_r_plan.txt | grep '^GPU=' || true)
echo "== ${#CMDS[@]} job(s) planned"
if [ "${1:-}" != "--go" ]; then echo "(dry run: re-run with --go to submit)"; exit 0; fi
for c in "${CMDS[@]}"; do echo "+ $c"; eval "$c"; done
