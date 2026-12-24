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

## Amendment 2026-12-22

CP-10d 0041 (Yasmeen, 2026-12-22), written before any Stage D run (none has been submitted). Recorded by
`python scripts/stage_d/record_b4.py --amend 2026-12-22`.

1. **NI / Dolly-15k test schedule** (adopts the proposal in docs/STAGE_C.md "LLM evaluation cost"): the test set is
   evaluated in rounds 5, 10, 15 and 16-25 (1-based; 13 of 25 rounds), i.e. `prism_eval_schedule: sparse`,
   `prism_eval_test_every: 5`, `prism_eval_test_last: 10` in config/experiments/stage_c/{natural_instruction,
   dolly15k}/base.yaml (scripts/stage_c/make_configs.py), used by every NI / Dolly run of blocks P, S1 and S2. This
   replaces "test evaluated every round" (section Runs) for NI / Dolly only; the other datasets are unchanged.
   **The endpoint is unchanged:** the mean of the last 10 rounds is the mean of the evaluations of rounds 16-25,
   exactly the 10 evaluations every-round testing would use (significance.last10 takes the last 10 evaluated rounds).
   Best-over-rounds (reported, never part of a verdict) is over the 13 evaluated rounds. A run is complete when it
   has all 25 rounds, as before. Time limits keep the frozen rule (2 x measured seconds per round x rounds), where
   the measured LLM round includes a full test evaluation, so the limits stay conservative.
2. **Deviation, LEDGAR:** every LEDGAR group runs on the RTX PRO 6000 only and **one run per GPU** (scripts/stage_d/
   plan.py PIN_GPU / PIN_PACK), whatever its measured peak. Reason: one fedprism-family LEDGAR run had 43.6 GB
   allocated when it ran out of memory on a 44.4 GB L40S (smoke job 6873370), and two co-packed LEDGAR runs ran out
   of memory on an RTX PRO 6000 (job 6873381). This departs from "groups alternate L40S / RTX PRO 6000 within each
   dataset (about half each)" and from packing up to MAX_PACK for LEDGAR; every pair is still on one device model.
3. **Times across device models:** the smoke measured each (dataset, arm) on one device model, while a Stage D group
   runs all its arms on one model. A time measured only on the other model is converted with the measured ratio
   s_round(L40S) / s_round(RTX PRO 6000) = the median over every (setting, arm) measured on both models (CP-10
   confirmation runs with every-round evaluation, `--runs log/`, and any smoke arm measured on both), then the frozen
   x2 margin applies (time limit = max(4 h, 2 x converted seconds per round x rounds), capped at 7 days). This replaces
   "uses that measurement (flagged)". make_submit.py prints the ratio, the number of pairs and every converted arm,
   and writes no submit file if a conversion is needed but no pair exists.
4. **Secondary endpoints** (Yasmeen, 2026-12-22; descriptive, no tests, no new runs): for EVERY arm of every Stage D
   setting (blocks P, S1, S2, S3 and S4 when run), all reported, none selected: the seed SD of the endpoint (sample SD
   over seeds), the worst-seed endpoint, rounds-to-target (target = 0.95 x FedHera M2's mean endpoint in the same
   setting; per run the first evaluated round with test metric >= target; median over the runs that reach it, plus the
   number that never do; not defined in S3, which has no FedHera M2) and the collapse count (runs with a single
   predicted class on the test set at an evaluated round > 2, the B4 rule; defined where test prediction statistics
   are logged, CIFAR-100 and DomainNet-121, reported as n/a for LEDGAR, NI and Dolly-15k). Complete runs of the
   registered seeds only. `scripts/stage_d/stats.py` (secondary_endpoints) prints them after the families.
5. **New SECONDARY block S4, "PRISM as a plug-in" (opt-in)**: HETLoRA and FlexLoRA with their server average replaced
   by the PRISM estimator with the frozen S2 settings (prism_agg adaptive, Kalman, stage2 s2; inclusion probability 1,
   since their allocation is deterministic; the baseline's own client weights; one tier), arms `hetlora_prism` and
   `flexlora_prism` (algorithms/engine/ffm_rankhet.py `rankhet_agg: prism`), each against its plain version, on the
   main settings of CIFAR-100, LEDGAR and DomainNet-121, seeds 10-12: 18 new runs (the plain runs are those of P and
   S2). Families (same rule as the other secondary families): `hetlora_prism - hetlora` and `flexlora_prism -
   flexlora`, each Holm across the 3 datasets, pairs (setting, seed) on one device model (S4 runs are separate jobs of
   the same groups, so the same device model). With PRISM off (prism_agg eq3, no Kalman, no stage2) the plug-in path
   reproduces the plain baseline (tested). S4 is submitted only with `make_submit.py --include-s4`; its GPU-hours are
   printed separately (timed by the plain arms' measurements). If S4 is not run, its families are reported as
   WITHHELD and are not results.


## Amendment 2026-12-23

CP-10d 0042 (Yasmeen, 2026-12-22), written before any Stage D run (none has been submitted). Reason: compute budget;
no Stage D or Stage C result was seen (only the smoke's times and peak memory). Recorded by
`python scripts/stage_d/record_b4.py --amend 2026-12-23`.

1. **Scope, S1** (other splits and RoC 1:1:1): only CIFAR-100 and DomainNet-121, every non-main Stage C setting of
   each (5 per dataset), the same arms as P, **seeds 10-12** (scripts/stage_d/registry.py S1_DATASETS / S1_SEEDS).
   S1 on LEDGAR, NI and Dolly-15k is dropped. P, S2, S3 and S4 are unchanged. The S1 families keep their rule (per
   baseline, Holm across the S1 settings that are run). Run counts:

   | block | runs |
   |---|---|
   | P | 175 |
   | S1 | 210 |
   | S2 | 220 |
   | S3 | 39 |

   Total 644 runs (S4, opt-in: 18 more). This replaces the S1 row (525) and "Total 959 runs" of section Runs.
2. **Devices by memory, balanced:** a (dataset, setting, seed) group may run on the L40S only if every arm it runs has
   a measured peak (latest smoke attempt) with 1.3 x peak <= the L40S's usable memory (GPU memory - 1 GB); NI arms
   additionally need a measurement made with the 0042 code (per-phase peaks logged); an arm without such a
   measurement counts as not fitting. Other groups run on the RTX PRO 6000. Among groups that fit both models, the
   model is chosen to minimise the overall expected wall-clock (scripts/stage_d/plan.py balance: largest groups first
   onto the model whose QOS finishes earlier, then single-group moves while the simulated wall-clock of the submit
   order drops). Every group still runs on ONE device model. This replaces "groups alternate L40S / RTX PRO 6000
   within each dataset (about half each)" and the LEDGAR RTX-only pin of amendment 2026-12-22 item 2 (LEDGAR now
   follows the memory rule; its measured peaks do not fit the L40S). LEDGAR stays one run per GPU.
3. **Proxy times:** a run without a measurement on its own setting uses the same arm's main-setting measurement
   multiplied by (clients per round of its config / of the main config); the job's own rounds multiply it as for
   every job, then the frozen x2 margin applies. make_submit.py lists every job that uses a proxy.
4. **Wall-clock cap:** make_submit.py writes no submit file if the overall expected wall-clock (8 concurrent jobs per
   QOS, the QOS in parallel, jobs started in file order) exceeds 14 days; it prints what would need cutting (per block
   and dataset: runs, GPU-hours and the wall-clock without it, and the smallest cut in the order S4, S3, S1, S2). P is
   never proposed for cutting. Any cut is a further dated amendment.
5. **Memory fixes that do not change results** (tests/test_cp10d_0042.py, CPU; GPU checks in the memory re-smoke):
   * Fed-PLoRA: the 16 parallel rank-1 adapters of each module saved their own activations for the backward pass
     (about +62 GB at LEDGAR's batch of 128; the smoke's out-of-memory on the 95 GB card). Their forward now runs under
     non-reentrant checkpointing with the RNG state preserved: the same autograd graph, recomputed saved tensors.
     Bitwise identical losses, parameters and RNG state on the CPU (with and without autocast).
   * NI / Dolly-15k evaluation: `stage_c_eval_micro: 8`: each batch of 32 prompts (generation) or examples
     (teacher-forced ROUGE-L) runs through the model in chunks of 8 rows with the batch's own padding; the batches and
     the per-batch averaging are unchanged. Identical texts and metrics on the CPU; the re-smoke compares the chunked
     and unchunked evaluation of the first 256 test prompts on the GPU (`stage_c_eval_compare`) and fails the run if
     anything differs. If that GPU check fails, chunking is switched off (`stage_c_eval_micro` removed) by a further
     amendment before any Stage D run.
   * Between training and evaluation every round: gc.collect() and torch.cuda.empty_cache(); per-phase peak memory
     (train, eval, generate, teacher_forced) and the allocated memory after each client are logged (rounds.jsonl
     `mem`, STAGE_C_PEAK_MEM `phases`). No computation changes.
   Training batch sizes and every training hyperparameter are unchanged.

## Amendment 2026-12-23b

CP-10d 0044 (Yasmeen, 2026-12-23), written before any Stage D run (none has been submitted) and with no Stage D
result seen. Reason: a pre-registered ablation of the method on its own client side. This is the second amendment of
2026-12-23; it carries the suffix "b". Recorded by `python scripts/stage_d/record_b4.py --amend 2026-12-23b`.

1. **New block S5, opt-in**: ablations of the method on the FedHera client side (native tiers, M2), and two server
   momentum controls ("is PRISM just momentum?"). It is submitted only with `make_submit.py --include-s5`, and its
   jobs, runs and GPU-hours are printed on their own either way.
   - Settings: the main settings of CIFAR-100 (pat10_roc631) and DomainNet-121 (pat15d1_roc631).
   - Seeds: **10-12**.
   - Arms: the three PRISM ablations are `sc_fedhera_prismagg_m2.yaml` with only the PRISM flags below changed;
     client side, tiers, weights (n_i, renormalised over the contributors), contributor sets (r_main > 0) and every
     other key are identical. The two momentum controls are `sc_fedhera_m2.yaml` (FedHera's own aggregation) with
     only `server_momentum` / `server_lr` added. The marker refers to docs/ALGORITHM.md section 8.

   | arm | flags changed | marker | the server step becomes |
   |---|---|---|---|
   | `fedhera_prismagg_meanonly` | `prism_kalman: false`, `prism_stage2: null` | A5′ | the contributor-renormalised weighted mean $z$ |
   | `fedhera_prismagg_s1only` | `prism_kalman: false`, `prism_stage2: s1` | A5 | $\kappa z$ every round (S1 shrinkage, $z$ when one contributor), no temporal filter |
   | `fedhera_prismagg_nogate` | `prism_kalman: true`, `prism_stage2: null` | A4 | the trust-clipped Kalman output every round after initialisation, no S2 gate |
   | `fedhera_m2_fedavgm` | `server_momentum: 0.5`, `server_lr: 1.0` (on `sc_fedhera_m2.yaml`) | A1m | FedHera's sum $s_t=\sum_{i\in S_t}\omega_i\Delta_i$; $b_t=0.5\,b_{t-1}+s_t$ ($b_0=s_0$); $\Delta W\mathrel{+}=1.0\,b_t$ |
   | `fedhera_m2_fedavgm_m09` | `server_momentum: 0.9`, `server_lr: 0.1` (on `sc_fedhera_m2.yaml`) | A1m | as above with $b_t=0.9\,b_{t-1}+s_t$, $\Delta W\mathrel{+}=0.1\,b_t$ |

   - **Momentum in the FedHera engine (new code):** `algorithms/engine/ffm_fedhera.py` `fedhera_server_update`. It
     follows the FedPRISM engine's FedAvgM: the buffer is per module, and modules without uploads in a round get
     $s=0$, so their buffer decays and is still applied. With `server_momentum` 0 (every other FedHera arm,
     including the method) the same statements as before run, bit for bit. A nonzero momentum is refused with
     `fedhera_agg: prism`, and `server_lr` ≠ 1 without momentum is refused. The values (0.5 / 1.0 and 0.9 / 0.1)
     were fixed by Yasmeen before any run and are not tuned.
   - **Reference:** `fedhera_prismagg_m2`. Its seeds 10-12 are P runs while it is the B4 winner. If the full-pool
     check makes FedPRISM r16 the method, S5 runs the reference itself (6 more runs).
   - **Runs:** 30 (36 in that case). `fedhera_m2` itself is a P baseline (seeds 10-14). The counts of section Runs
     and of amendment 2026-12-23 are unchanged; S5 is outside the total, like S4.
   - Code: scripts/stage_d/registry.py S5_DATASETS / S5_ARMS / S5_SEEDS, and the configs from
     scripts/stage_c/make_configs.py `s5_arm`.
2. **Devices and times:**
   - S5 runs are their own jobs, in the same (dataset, setting, seed) group as the method's run of that seed, so they
     run on the same device model as the PRISM and FedHera arms of the group.
   - Each is timed and placed by its base arm's measured time and peak memory (`fedhera_prismagg_m2` for the PRISM
     ablations, `fedhera_m2` for the momentum controls). The client work is identical; only the server rule differs.
   - In the cut order of amendment 2026-12-23 item 4, S5 comes first: S5, S4, S3, S1, S2.
3. **Statistics (SECONDARY S5):** one family per S5 arm (5 families), `fedhera_prismagg_m2` − arm, across the
   2 settings, with Holm across them and the rule of the secondary families (margin ≥ 0.010, one-sided paired t p_holm < 0.05,
   bootstrap CI lower bound > 0). The family is WITHHELD until all 6 pairs are complete. S5 results are reported as
   ablations and are not main claims. If S5 is not submitted, the families are reported as not run.
4. **Checks** (tests/test_cp10d_0044.py, CPU): each arm reproduces its section-8 formula on the real engine path. This
   is main.py on the DomainNet-121 fixture, with every server step of every module recomputed from its inputs by an
   independent shadow. The engine applies exactly that update. `test_ablation_points` is reused on the engine's
   server branch. The momentum controls equal $b_t=m\,b_{t-1}+s_t$, $\Delta W\mathrel{+}=\eta_s b_t$ on the real
   engine path, recomputed independently from each round's uploads.

## Amendment 2026-12-23c

CP-10d 0045 (Yasmeen, 2026-12-23), written before any Stage D run (none has been submitted) and with no Stage D
result seen. Reason: complete the S5 ablation of the method, so that each part is removed one at a time and the
"mean only" step is split into its two changes against FedHera's sum. This is the third amendment of 2026-12-23; it
carries the suffix "c". Recorded by `python scripts/stage_d/record_b4.py --amend 2026-12-23c`.

1. **S5 seeds: 10-14 for every S5 arm** (amendment 2026-12-23b had 10-12). Settings unchanged: the main settings of
   CIFAR-100 (pat10_roc631) and DomainNet-121 (pat15d1_roc631).
2. **Three new S5 arms.** Each differs from its base config in one key only. Markers refer to docs/ALGORITHM.md
   section 8.

   | arm | base | key changed | marker | the server step becomes | question it answers |
   |---|---|---|---|---|---|
   | `fedhera_prismagg_noshrink` | `sc_fedhera_prismagg_m2.yaml` (the method) | `prism_stage2: s2b` | A3 | gate closed: the raw contributor mean $z$ instead of $\kappa z$; gate open, Kalman filter and initialisation round unchanged | how much the method loses without the S1 shrinkage (full minus one part, leave-one-out) |
   | `fedhera_agg_renorm_only` | `sc_fedhera_m2.yaml` (FedHera) | `fedhera_agg_renorm: true` | A1r | $\Delta W_k\mathrel{+}=\sum_{i\in U_k}\frac{\omega_i}{\sum_{U_k}\omega}\Delta_{ik}$ over the uploaders $U_k$ of module $k$ ($r^{\mathrm{tot}}_{ik}>0$), tail-only uploads kept | does renormalising FedHera's weights per module alone change accuracy |
   | `fedhera_agg_exclude_only` | `sc_fedhera_m2.yaml` (FedHera) | `fedhera_agg_exclude_tail: true` | A1x | $\Delta W_k\mathrel{+}=\sum_{i:\,r^{\mathrm{main}}_{ik}>0}\omega_i\Delta_{ik}$, $\omega_i$ over $S_t$ not renormalised | does leaving out tail-only uploads alone change accuracy |

   - Both changes together are the S5 arm `fedhera_prismagg_meanonly` (A5′), so A1 → A1r / A1x → A5′ → A5 → A4 →
     method, and the method minus each of shrinkage (A3), Kalman (A5) and gate (A4), are all on the same seeds.
   - **Stated before any run:** A1r is identical to `fedhera_m2` in every round where every selected client uploads
     every module ($\sum_{U_k}\omega=1$), and A1x is identical in every round with no tail-only upload
     ($r^{\mathrm{main}}_{ik}=0<r^{\mathrm{tot}}_{ik}$). On the CPU test fixture neither happens, so there both arms
     equal FedHera. A null result for A1r or A1x is reported as such, with the fraction of rounds where its condition
     arose (rounds.jsonl `ranks_by_tier.modules_trained` against the number of modules).
3. **New code:** two flags of `algorithms/engine/ffm_fedhera.py` `fedhera_server_update`, `fedhera_agg_renorm` and
   `fedhera_agg_exclude_tail` (FEDHERA_DEFAULTS false). Both off: the statements of amendment 2026-12-23b run
   unchanged, bit for bit, in every existing FedHera arm. Either flag is refused unless `fedhera_agg: fedhera`.
   Values are fixed; nothing is tuned.
4. **Runs:** S5 has 8 arms × 2 settings × 5 seeds = **80 runs** while `fedhera_prismagg_m2` is the B4 winner (its
   seeds 10-14 are then P runs), and **90** if the full-pool check makes FedPRISM r16 the method (S5 then runs the
   reference itself, 10 more runs). This amendment adds 50 of them: the 3 new arms on seeds 10-14 (30) and seeds
   13-14 of the 5 arms of 2026-12-23b (20). The counts of section Runs and of amendment 2026-12-23 are unchanged;
   S5 stays outside the total and opt-in (`make_submit.py --include-s5`).
5. **GPU-hours:** `make_submit.py` prints them from the measured smoke times, which exist only on Aoraki: a line per
   S5 arm, the S5 total, and the line `S5 added by amendment 2026-12-23c (...)` with its runs and expected / reserved
   GPU-hours. A packed job's hours are shared equally among its runs. Devices, times and the cut order are those of
   amendment 2026-12-23b item 2: the new arms are timed by their base arm (`fedhera_prismagg_m2` for noshrink,
   `fedhera_m2` for the two flag arms).
6. **Statistics (SECONDARY S5):** one family per S5 arm (now 8), `fedhera_prismagg_m2` − arm, across the 2 settings,
   with Holm across the 8 families and the rule of amendment 2026-12-23b item 3. A family is WITHHELD until all 10
   pairs (2 settings × 5 seeds) are complete.
7. **Checks** (tests/test_cp10d_0045.py, CPU): the configs differ from their base in the one key; the flags match
   their formulas on synthetic uploads with tail-only and skipped modules, and both together equal PRISM's
   mean-only estimate; on the real engine path (main.py, DomainNet-121 fixture) every server update of the two flag
   arms equals its formula recomputed independently, both as allocated and with tail-only and skipped uploads forced
   in the probe's allocation; every PRISM step of the noshrink arm equals an independent shadow of the gate, the
   Kalman filter and the closed-gate raw mean, with the gate seen both open and closed.

## Amendment 2026-12-24

CP-10d 0051. Yasmeen, 2026-12-24, with no Stage D result seen (no Stage D run submitted). Compute and submission only: no run, arm,
seed, config, endpoint or statistic changes. Re-hash with `python scripts/stage_d/record_b4.py --amend 2026-12-24`.

1. **Capacity (Yasmeen's check, 2026-12-24):** the L40S has 9 GPUs in total (aoraki31-33), all in use; the RTX PRO
   6000 has 32 (4 nodes × 8), 25 in use by others. Both rtx6000 QOS have OverPartQOS (8 + 4 jobs).
2. **RTX6000 first:** every (dataset, setting, seed) group runs on the RTX PRO 6000, except groups already pinned in
   scripts/stage_d/sweep_pins.json, which keep their model. One device model per group, as before. The balancing of
   amendment 2026-12-23 is not used.
3. **Packing on the RTX PRO 6000 by measured peak:** within a group, in arm order, a run joins the current job while
   the job holds fewer than the cap (3 on CIFAR-100 and DomainNet-121, 2 on LEDGAR, Natural Instructions and
   Dolly-15k) and the sum of the measured peaks of its runs stays at most 85 GB. This replaces LEDGAR 1 per GPU
   (amendment 2026-12-22) and NI / Dolly 1 per job. An arm with no measured peak runs alone. Runs that share a GPU are
   separate processes with their own seeds, so packing changes no result. Two LEDGAR or NI / Dolly runs share a GPU
   only when their re-measured peaks add up to at most 85 GB (the memory changes of amendment 2026-12-24b and the
   re-smoke).
4. **Wall-clock and the 14-day check:** jobs of a model start in file order on a conservative planned concurrency,
   8 RTX6000 jobs and 3 L40S jobs (scripts/sbatch/aoraki_plan_slots.conf), whatever the QOS limits. The 14-day refusal
   applies to the full submit and to `--sweep-held`; `--sweep-safe` writes its files whatever the full plan's
   wall-clock (SWEEP_D amendment 2026-12-23b).
5. **Submission:** RTX6000 jobs are spread over rtx6000_unlimited and rtx6000_advanced by round-robin in proportion to
   MaxJobsPU (8 : 4 = 2 : 1) in file order (scripts/sbatch/aoraki_qos.conf; a QOS can be turned off there; gpu_unlimited
   is off until its limit is known). L40S stays on gpu_advanced. Partition, pin and every other sbatch flag are
   unchanged.

## Amendment 2026-12-24b

CP-10d 0051. Yasmeen, 2026-12-24, with no Stage D result seen (no Stage D run submitted). These are implementation details: the
computed update and the evaluation are the same, and no arm, seed, config value of the method, endpoint or statistic
changes. Re-hash with `python scripts/stage_d/record_b4.py --amend 2026-12-24b` (after 2026-12-24).

1. **LEDGAR micro-batching (Yasmeen: yes).** The training batch stays 128 (512 tokens). Each batch's forward and
   backward run in chunks of 32 rows (`train_micro_batch: 32`, utils/micro_batch.py). Each chunk's mean loss is
   scaled by (rows / 128), the gradients add up, and there is one optimizer step per batch, as before. For LEDGAR's
   row-mean cross-entropy this is the full-batch gradient up to floating-point summation order. The key is refused
   on any other dataset.
   - **Dropout:** every nn.Dropout (BERT and LoRA) draws one mask for the whole batch at its first call and each
     chunk uses its rows. So the masks and the RNG consumed do not depend on the chunk size, and every later random
     draw is the same. With activation recomputation (fedplora) the recomputed forward reuses the mask.
   - **Arms:** the key is in every LEDGAR arm of this repository's engines (fedprism, fedhera, rankhet), alike. The
     three arms that run the unmodified original Fed-HeLLo engine (fedhello_original, exclusive_original,
     straggler_original) keep the original code and configs. They train the full batch at once, which is the same
     update within floating-point tolerance, but they draw dropout through torch's own kernel. Original code is
     never modified.
   - **Proof (tests/test_cp10d_0051.py, CPU, the env's versions):**
     - chunks of 16, 7 and 1 rows give the gradient of one chunk within fp tolerance, with dropout 0.1, and leave
       the RNG state identical;
     - with dropout 0 the chunked gradient equals the stock full-batch backward;
     - the same holds under non-reentrant checkpointing;
     - 3 AdamW steps of the engines' local training give the same LoRA weights;
     - real LEDGAR runs through main.py (fedprism, fedhera_m2, fedplora) give the same training loss and test
       macro-F1 every round.
2. **LEDGAR FIM in the smoke:** LEDGAR's FIM runs from round 50, so a 3-round smoke never measured its memory. The
   smoke wrappers (only) set `fim_prior_epoch = 1`, `fim_every_iter = 2`, so the smoke's round 3 runs one FIM pass
   and the measured peak includes it. The Stage D configs are unchanged.
3. **NI / Dolly evaluation memory.** The smoke's evaluation also ran the unchunked comparison pass (stage_c_eval_compare,
   256 prompts in batches of 32 at once). That pass happens only in the smoke, but its memory was counted in the
   evaluation peak and in peak_gb, which sizes the packing. It is now recorded separately (`eval_compare` in
   peak_phases), with caches freed before and after. The comparison itself still runs and must still be identical.
   Each generation and teacher-forced batch also returns its cached blocks (torch.cuda.empty_cache). Generation
   grows the KV cache one token at a time, so finished blocks stay reserved and fragmented. Nothing computed
   changes: the same model, prompts, chunks of 8 rows, greedy decoding and at most 128 new tokens. NI / Dolly stay
   on the RTX PRO 6000. They pack 2 per GPU when the re-measured peaks of the two runs add up to at most 85 GB
   (amendment 2026-12-24).
4. **Re-smoke (you submit):** `python scripts/stage_c/smoke.py memory --write scripts/stage_c/memory_resmoke.sh`,
   then `bash scripts/stage_c/memory_resmoke.sh`. This covers every LEDGAR, Dolly and NI arm on the RTX PRO 6000, one
   run per GPU. Then run `python scripts/stage_c/smoke.py merge` and give the merged file to `make_submit.py --smoke`.

## Amendment 2026-12-24c

CP-10d 0052. Yasmeen, 2026-12-24, with no Stage D result seen. Re-hash with
`python scripts/stage_d/record_b4.py --amend 2026-12-24c` (after 2026-12-24b). Stage D is on hold until the
CP-10d 0052 pipeline (docs/SWEEP_D.md amendment 2026-12-24) has recorded step L, the confirmation and the LEDGAR / NI /
Dolly lrs; `make_submit.py`, `submit_job.sh` and `stats.py` refuse without them (scripts/stage_d/tuned.py).

1. **Method slot:** the method the confirmation adopted (docs/PIPELINE_0052.json 'confirm'), else the B4 winner.
2. **Learning rates (pre-registered; no arm takes the method's lr unless it is the method or one of its ablations):**
   CIFAR-100 and DomainNet-121 (all their settings, S3 included): an arm tuned in step L its lr; the method its lr
   family's lr; arms with the same client work as a tuned arm that arm's lr (fedhello_original as fedhello_fixed,
   fedhera_m1 as fedhera_m2, flexlora_samples as flexlora, the S4 plug-ins as their plain arm); S5 ablations of the
   method the method's lr, S5 FedHera-side controls FedHera M2's; any other arm its a-priori lr x the median over the
   tuned baselines (FedHera M2, FlexLoRA, HetLoRA, Fed-HeLLo fixed, FedPLoRA) of tuned / a-priori. LEDGAR / NI /
   Dolly: the method and FedHera M2 their recorded lrs, FedHera M1 FedHera M2's, any other arm its a-priori lr x
   FedHera M2's tuned / a-priori. Caveat recorded: CIFAR-100 / DomainNet lrs were tuned at 100 rounds.
3. **Configs:** a run whose recorded lr equals its registered config's lr, with no other change, uses the registered
   config unchanged (a run already made from it counts). Every other run uses
   config/experiments/stage_d_tuned/<dataset>/<setting>/sc_<arm>.yaml (S3: stage_d_tuned/s3/<setting>/), its
   registered base plus the method's flags and local_lr; run discovery gives them the registered setting keys. On Stage
   D seeds a run counts only if it was made from the config the records give it.
4. **S5 re-based on the method:** PRISM ablations take the method's flags plus their own (dropped if the method has no
   PRISM aggregation, or identical to the method); FedHera-side controls unchanged; one leave-one-out arm per new
   mechanism of the method (`<method>_no_fcurv`, `_no_fisheragg`, `_no_prism`) unless it equals FedHera M2 or
   FedHera + PRISM. Seeds, settings, blocks, endpoints, statistics, the 14-day check and the packing are unchanged.
