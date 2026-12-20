# Stage D: final confirmation (PRE-REGISTRATION DRAFT, CP-10d 0035, 2026-12-19)

**Status: DRAFT.** Written before B4 is decided and before any Stage D run. Yasmeen freezes it (edits the open
decisions at the end, then commits "Stage D frozen" with the date) before the first Stage D job is submitted; nothing
below may change afterwards. The run set is the code in `scripts/stage_d/registry.py`; this text and that file must
agree (tests/test_stage_d.py checks the counts quoted here).

## Method slot

**B4 recorded (2026-12-20, CP-10d 0036): FedPRISM = FedHera + PRISM (`fedhera_prismagg_m2`)**, docs/B4_RECORD.json,
from the B1 / B1b report in docs/b4/prism_r_report.txt, by Yasmeen's rule (validation only): r32 / r64 do not beat
FedHera M2 (r32 pooled 0.5495 vs 0.6675; r64 0.3976 and collapsed), FedHera + PRISM does (0.6759 vs 0.6675, +0.0084, no
collapse, upload 1.00x M2; client side identical to M2, so the same per-tier memory). The pooled score is main +
budget_3_6_12 at dev seeds 0-2, as in that report.

**FedPRISM = the winner of B4.** B4 picks among {FedPRISM r16 (frozen S2), FedPRISM r32, FedPRISM r64,
FedHera + PRISM, FedPRISM-R} under the rule in docs/PRISM_R.md ("B4 update"): pooled validation over main +
budget_3_6_12 + k5, development seeds 0-4, no collapse, upload bytes per round <= FedHera M2, per-tier memory <= the
tier budget, ties < 0.001 go to the simpler method. The decision is recorded once with
`scripts/stage_d/record_b4.py` in `docs/B4_RECORD.json` (winner, who, date, the sha256 of the B4 verdict output, the
commit). The planner's job list, the submit script, every Stage D job and the Stage D analysis refuse to run until that
file exists and is valid. FedPRISM-R has no configs yet, so it cannot be recorded until they exist. After the record
the method is frozen: no flag, rank, LR or schedule of it changes.

## Runs

Fresh seeds only: **10-14** (never used before). Secondary settings with 500 rounds or an LLM use seeds **10-12**
(decided here, before any run). Every run: no validation hold-out (every training example is used), test evaluated
every round with RNG-isolated evaluation, the shared CP-10 fix flags; data, splits, models, LRs and metrics of
docs/STAGE_C.md, unchanged. The main setting of a dataset is its paper's proposed non-IID split with RoC 6:3:1.

| block | what | settings | arms | seeds | runs |
|---|---|---|---|---|---|
| P (primary) | FedPRISM and the primary baselines | the main setting of CIFAR-100 (10/1.0), LEDGAR (10/1.0), DomainNet-121 (15/D1), NI (15/1.0), Dolly-15k (1/1.0) | FedPRISM, fedhello_original (fedhello_fixed on NI / Dolly), FedRA, HETLoRA, FedHera M2, FedHera M1, Fed-PLoRA | 10-14 | 175 |
| S1 | other splits and RoC 1:1:1 | the other 5 Stage C settings of each dataset | as P | 10-12 | 525 |
| S2 | other baselines and the fixed ablation | main settings | fedhello_fixed (the "fixed" ablation), straggler, exclusive, FlexLoRA, FLoRA, FlexLoRA / FLoRA with sample weighting, FedAvgM 0.5, straggler / exclusive through the original engine (CIFAR-100, LEDGAR, DomainNet-121) | 10-14 | 220 |
| S3 | CIFAR-100 CP-10 settings | staged_budget_3_6_12, staged_k5 (100 rounds), staged_r500 (500 rounds): the confirm_* configs in their own folders | FedPRISM, fedhello_original, fedhello_fixed | 10-14 (r500: 10-12) | 39 |

Total 959 runs (a run needed by two blocks is run once). Rounds: 500 for CIFAR-100 / LEDGAR / DomainNet-121 (paper
configs), 25 for NI / Dolly-15k, 100 or 500 in S3. Resource curves (upload / download / total bytes per round, accuracy
against total bytes, peak memory from the memory check) come from these runs' logs; they need no extra runs.

## Endpoint and statistics

Endpoint: the dataset's primary test metric (top-1 accuracy; LEDGAR macro-F1; NI / Dolly ROUGE-L of greedy generation,
docs/STAGE_C.md), **mean of the last 10 rounds**; best-over-rounds is reported next to it and is never part of a
verdict. Pairs: (setting, seed); a pair enters only if both runs are complete, RNG-isolated and ran on the same device
model (guaranteed by the device rule below).

**PRIMARY**, one family per baseline B in {fedhello_original, FedRA, HETLoRA, FedHera M2, FedHera M1, Fed-PLoRA}:
FedPRISM - B on the main setting of each of the 5 datasets, **Holm across the 5 datasets**. A claim is made **per
dataset**, only if all of: mean paired margin >= 1.0 point (0.010), one-sided paired t-test p_holm < 0.05, bootstrap
95% CI of the mean margin (10,000 resamples, fixed generator) with lower bound > 0. The one-sided Wilcoxon signed-rank
p is reported, not part of the verdict.

**SECONDARY** (same rule; each family Holm across its own settings): S1 per primary baseline across the other splits /
RoC 1:1:1 of all datasets; S2 per other baseline across the 5 main settings; S3 per reference across the 3 CP-10
settings. Secondary results are reported as such and are not the paper's main claims.

**Withholding:** a family's verdicts are WITHHELD until every pre-registered pair of it is complete; partial tables
print as data only. **Power:** per dataset, from the measured SD of paired differences in the development runs (seeds
0-4, when they exist), the minimum detectable margin at 5 seeds (alpha 0.05 and Holm-first 0.01) and the seeds needed
for 1.0 point, printed before any Stage D verdict. NOT SIGNIFICANT means the data do not support the claim at that n.

Analysis: `python scripts/analysis/significance.py log/ --stage-d` (scripts/stage_d/stats.py).

## Devices and time limits

Every (dataset, setting, seed) group runs on ONE device model, pinned by node feature (scripts/sbatch/
aoraki_gpu_nodes.conf); groups alternate L40S / RTX PRO 6000 within each dataset (about half each). Arms of a group are
packed up to the conf's MAX_PACK per job (NI / Dolly: one per job). Time limit per job = **measured seconds per round x
rounds x 2**, at least **8 h**, and at least **16 h** for 500-round and LLM jobs (Yasmeen, 2026-12-20). Measurements: the 3-round smoke
(scripts/stage_c/smoke.py, one round with the full every-round evaluation) and any run with every-round test evaluation
(CP-10 confirmation runs for S3). A job whose arm was measured only on the other device model uses that measurement
and is flagged; a setting measured only on its dataset's main setting is used only with `--allow-proxy` (flagged).
Unmeasured jobs get no time and no GPU-hours; the job list and the submit script refuse until every job is measured.
The planner prints expected GPU-hours (measured) and reserved GPU-hours (limits) per dataset, cheapest first, per block
and in total.

## Open decisions (Yasmeen, before freezing)

1. NI / Dolly-15k have no `fedhello_original` (the original engine has no causal-LM path); its primary slot there is
   `fedhello_fixed` (Fed-HeLLo through the fedprism engine with the shared fixes). Alternative: drop the slot on the
   LLMs (that family then has 3 datasets).
2. CIFAR-100 primary = the Stage C paper setting (10/1.0, RoC 6:3:1, 500 rounds), so all five datasets use their paper
   configuration; the CP-10 settings (100 rounds) go to S3. This changes the earlier proposal (CIFAR primary = CP-10
   main, 100 rounds); either is defensible, it must be fixed before the runs.
3. Seeds 10-12 for secondary 500-round and LLM settings (S1, S3 r500); primary 10-14 everywhere.
4. The a-priori LRs of docs/STAGE_C.md (LEDGAR 5e-4, DomainNet-121 0.01, NI / Dolly 3e-4) are fixed for every arm.
5. Scope: S1 is the largest block (525 runs of mostly 500 rounds). The planner's GPU-hours after the smoke show its
   cost; cutting it (e.g. RoC 1:1:1 on the main split only) is allowed only before freezing.
6. FedPRISM-R needs configs before it can win B4.

## Submitting (CP-10d 0036)

`scripts/stage_d/submit_all.sh` is the one submit script: 691 lines, each
`bash scripts/stage_d/submit_job.sh <GPU> <TIME> <job> <seed> <configs> <arms>`, cheapest datasets first (by reserved
GPU-hours), groups alternating L40S / RTX PRO 6000 within each dataset. It is generated by
`scripts/stage_d/make_submit.py`. As committed, nothing is measured yet, so every TIME is its floor (8 h; 500-round and
LLM jobs 16 h). After the smoke, `python scripts/stage_d/make_submit.py --smoke log/stage_c_smoke_*/smoke.json --runs
log/` rewrites it with max(floor, 2 x measured). A job whose real duration exceeds its floor is stopped at the limit,
so measure first. Every line refuses to submit without the B4 record; every job re-checks it on the node.

## Commands

```
python scripts/stage_d/plan.py --winner fedprism_r32 --smoke log/stage_c_smoke_*/smoke.json --runs log/   # planning only
python scripts/stage_d/record_b4.py --winner <B4 winner> --report <B4 verdict output> --by "Yasmeen"       # once
git add docs/B4_RECORD.json && git commit -m "B4 recorded"
scripts/stage_d/submit_stage_d.sh --smoke log/stage_c_smoke_*/smoke.json --runs log/           # dry run: plan + commands
scripts/stage_d/submit_stage_d.sh --go --smoke log/stage_c_smoke_*/smoke.json --runs log/      # submits every job
python scripts/analysis/significance.py log/ --stage-d                                        # after the runs
python -m pytest -q tests/test_stage_d.py
```
