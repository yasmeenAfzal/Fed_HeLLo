# Stage D: final confirmation (PRE-REGISTRATION, FROZEN 2026-12-20, CP-10d 0037)

**Status: FROZEN** on 2026-12-20 by Yasmeen's instruction, with the draft's defaults (section "Decisions"). Written
before any Stage D result existed (the Stage D jobs submitted on 2026-12-20 were cancelled before finishing; their
incomplete runs are deleted and never analysed). The sha256 of this file and of `scripts/stage_d/registry.py` (the
run set in code) are stored in docs/B4_RECORD.json; the planner, the submit scripts, every Stage D job and the
analysis refuse to run if either file changes. tests/test_stage_d.py checks that the two agree on the counts below.

## Method slot

**FedPRISM = the winner of B4**, under the rule in docs/PRISM_R.md ("B4 update"; validation only).

1. Recorded 2026-12-20 (CP-10d 0036, docs/B4_RECORD.json, status **provisional**): FedHera + PRISM
   (`fedhera_prismagg_m2`). On the B1 / B1b report (main + budget_3_6_12, dev seeds 0-2; docs/b4/prism_r_report.txt):
   r32 / r64 do not beat FedHera M2 (r32 pooled 0.5495 vs 0.6675; r64 0.3976 and collapsed); FedHera + PRISM does
   (0.6759 vs 0.6675, +0.0084, no collapse, upload 1.00x M2; client side identical to M2, so the same per-tier memory).
2. **Pre-registered full-pool check** (2026-12-20, before those runs exist): the pool of the B4 rule, main +
   budget_3_6_12 + k5 x development seeds 0-4, arms fedhera_m2 and fedhera_prismagg_m2 (fedprism r16 reported),
   validation accuracy, last-10 mean per run, mean over the 15 runs. **The decision stands iff the full-pool gain of
   fedhera_prismagg_m2 over fedhera_m2 is > 0 and fedhera_prismagg_m2 has no collapse; otherwise FedPRISM r16 (frozen
   S2) is the method.** Incomplete runs never count; a missing run withholds the check. Computed by
   `prism_r_report.py --b4-full-pool`, recorded once by `record_b4.py --finalize` (status **final**).
3. Stage D needs status final. After that the method is frozen: no flag, rank, LR or schedule of it changes.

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
packed up to the conf's MAX_PACK per job (NI / Dolly: one per job). **Time limit per job = max(4 h, 2 x measured
seconds per round x rounds), capped at 7 days** (Yasmeen, 2026-12-20). Measurements: the 3-round smoke
(scripts/stage_c/smoke.py: one round with the full every-round evaluation, per dataset and arm on the main setting,
used for that arm's other settings of the same dataset, flagged) and runs with every-round test evaluation
(CP-10 confirmation runs for S3); incomplete runs are never used. A job whose arm was measured only on the other device
model uses that measurement (flagged). Unmeasured jobs get no time: the submit script is not written until every job
is measured. `scripts/stage_d/make_submit.py` prints the GPU-hours per dataset and per device model, the number of jobs
and the expected wall-clock time with 8 concurrent jobs per QOS, and splits the submit file into waves when a per-user
submit limit is given.

## Decisions (frozen with the defaults, 2026-12-20)

1. NI / Dolly-15k: the unmodified original engine **cannot run them**: it has no causal-LM loader, metric or FIM
   (utils/original_adapter.py refuses both datasets; on CIFAR-100, LEDGAR and DomainNet-121 it runs, with only
   DatasetSplit / load_partition rebound). So on NI / Dolly only, the `fedhello_original` slot of the primary family is
   `fedhello_fixed` (Fed-HeLLo through the fedprism engine with the shared fixes). On the other three datasets the slot
   is the original engine.
2. CIFAR-100 primary = the Stage C paper setting (10/1.0, RoC 6:3:1, 500 rounds); the CP-10 settings are S3.
3. Seeds 10-12 for secondary 500-round and LLM settings (S1, S3 r500); primary 10-14 everywhere.
4. The a-priori LRs of docs/STAGE_C.md (LEDGAR 5e-4, DomainNet-121 0.01, NI / Dolly 3e-4), fixed for every arm.
5. S1 is included (525 runs).
6. The margin is 1.0 point (0.010) for every primary comparison.

## Submitting

`python scripts/stage_d/make_submit.py --smoke log/stage_c_smoke_*/smoke.json --runs log/ [--max-submit N]` writes
`scripts/stage_d/submit_all.sh` (or `submit_wave_01.sh`, ... under a per-user submit limit N), every line
`bash scripts/stage_d/submit_job.sh <GPU> <TIME> <job> <seed> <configs> <arms>`, cheapest datasets first. It refuses
until B4 is final, this file and the registry match their frozen hashes, and every job is measured.

## Commands

```
bash submit_b4_pool.sh                       # written by: python scripts/analysis/b4_pool_submit.py log/
python scripts/analysis/prism_r_report.py log/ --b4-full-pool --json b4_full_pool.json
python scripts/stage_d/record_b4.py --finalize --full-pool b4_full_pool.json
bash scripts/stage_c/smoke_submit_all.sh     # the 3-round smoke (two lines)
python scripts/stage_d/make_submit.py --smoke log/stage_c_smoke_*/smoke.json --runs log/
bash scripts/stage_d/submit_all.sh
python scripts/analysis/significance.py log/ --stage-d
```

Incomplete Stage D runs (cancelled or killed; seeds 10-14 with a Stage D job tag and no final round) are never used by
any planner or report. To free their disk space (deleted, not moved; seeds 0-9 and complete runs are never selected):
```
python scripts/stage_d/incomplete_runs.py log/            # lists them with sizes, writes log/stage_d_incomplete.txt
python scripts/stage_d/incomplete_runs.py log/ --delete   # deletes exactly the listed folders (each re-checked)
```

## Amendment 2026-12-21

CP-10d 0040, written before any Stage D run (none has been submitted). Operational rules only: the method, arms, seeds,
rounds, data, evaluation (test every round, full test set), endpoint and statistics above are unchanged. Recorded by
`python scripts/stage_d/record_b4.py --amend 2026-12-21` (re-hash, docs/B4_RECORD.json 'amendments').

1. **Measurements:** only the LATEST smoke attempt of each (dataset, arm) is used (`scripts/stage_c/smoke.py merge`,
   or the highest job id when several per-job smoke.json files are passed).
2. **Packing from measured memory** (Yasmeen, 2026-12-21): per-arm memory = 1.3 x the arm's peak reserved GPU memory
   measured in that smoke attempt (main.py's STAGE_C_PEAK_MEM line, smoke.json peak_gb; largest over device models).
   A job packs n = min(MAX_PACK, floor((GPU memory - 1 GB) / largest per-arm memory of its group)) runs, at least 1;
   NI / Dolly-15k one per job; a group with an arm whose peak was not measured runs one per job.
3. **Devices:** every LEDGAR group runs on the RTX PRO 6000 (a single LEDGAR run of the fedprism-family engines,
   BERT with batch 128 x 512 tokens in fp16, had 43.6 GB allocated when it ran out of memory on a 44.4 GB L40S in smoke
   job 6873370). Any other dataset with an arm whose per-arm memory exceeds the L40S's (GPU memory - 1 GB) is pinned to
   the RTX PRO 6000 the same way, and make_submit.py prints it. Every (dataset, setting, seed) group still runs on ONE
   device model, so every pair is on one device model; for a pinned dataset "about half each" does not hold.
4. **Evaluation code:** ROUGE-L generation uses utils/eval_ext.greedy_generate, which produces the same tokens as
   transformers' generate() (tested against it on CPU) without generate()'s integer prod, which cannot run on the RTX
   PRO 6000 with torch 2.0.1+cu118 (smoke job 6873381). main.py checks the CUDA operations a run needs at start-up.

Not adopted: a sparser NI / Dolly-15k test schedule (proposed in docs/STAGE_C.md "LLM evaluation cost"); Stage D
evaluates every round as stated above unless a later dated amendment, made before any Stage D run, adopts it.
