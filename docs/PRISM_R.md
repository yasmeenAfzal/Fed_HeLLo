# Stage B: the FedHera track (development only)

Pre-registered 2026-12-18 (CP-10d 0028), BEFORE any B1 / B1b run. Nothing here may change after the first B1 / B1b
run starts. Yasmeen's choice of the B4 communication reading was recorded on 2026-12-19 (upload bytes; section B4). Development runs only: no claim of the paper comes from them (claims come only from the Stage D
fresh-seed confirmation, seeds 10-14).

## Common protocol (B1 and B1b)

- Data and model: CIFAR-100, bone prior, pathological pat-10, RoC 6:3:1, 100 clients, 10 per round, 100 rounds,
  ViT-base, LoRA on query and value, local epoch 1 (tau 1), batch 128, local lr 0.01, fp16, the shared fix flags and
  the private client schedule of every CP-10 arm (config/experiments/fedprism_cp10/cp10_base_..._roc631.yaml).
- Settings: `main` (layer budgets 6 / 9 / 12) and `budget_3_6_12` (3 / 6 / 12).
- Seeds: development seeds 0, 1, 2 only.
- Validation: the fixed stratified hold-out of 5,000 training images (`prism_val_holdout: 5000`, seed 0, identical for
  every arm and seed), evaluated every round. Test accuracy is evaluated on the sparse schedule as in every development
  run, and is NOT read by any rule below (`scripts/analysis/prism_r_report.py` does not read it).
- Score of an arm: pooled mean, over the 6 (setting, seed) runs, of the mean validation accuracy of the last 10 rounds.
- No collapse: no evaluation round > 2 (0-based) with `val_stats.n_classes_pred == 1` (the rule of select_cp10.py).
- Completeness: every one of the 6 runs of every compared arm must exist, be complete (100 rounds), carry validation
  accuracy and val_stats, and the arms of one (setting, seed) group must have run on one device model. Otherwise no
  verdict is printed (WITHHELD).
- Pairing: existing development runs of fedprism (r16, S2) and of FedHera fix the device model of their group; the new
  arms run on that model. Groups without runs alternate L40S / RTX PRO 6000.

## Arms

| arm | config (in main/ and budget_3_6_12/) | what |
|---|---|---|
| fedprism_r16 | cp10_fedprism.yaml | the frozen FedPRISM (S2), rank 16 (existing runs reused) |
| fedprism_r32 | cp10_fedprism_r32.yaml | the same, LoRA rank 32, alpha 32 |
| fedprism_r64 | cp10_fedprism_r64.yaml | the same, LoRA rank 64, alpha 64 |
| fedhera_m1 | cp10_fedhera_m1.yaml | FedHera port, matched upload (for the accuracy-vs-bytes table only) |
| fedhera_m2 | cp10_fedhera_m2.yaml | FedHera port, its native tiers (4, 32) / (8, 48) / (16, 64): the reference |
| fedhera_prismagg_m2 | cp10_fedhera_prismagg_m2.yaml | FedHera M2's client side, PRISM aggregation (S2, pi = 1) |

## B1: FedHera M2 + PRISM aggregation

FedHera's client side at its native tiers is unchanged (SVD downlink, water-filling, prefix-gated training, frozen
tail, ATW). The server update of each module is the PRISM per-layer estimator over the clients that trained it
(r_main > 0) with the frozen FedPRISM stage flags (adaptive blend, Kalman, S2). Inclusion is deterministic (pi = 1), so
the HT / Hajek weights reduce to the uniform weights over the contributors (docs/FEDHERA_PORT.md). The config differs
from cp10_fedhera_m2.yaml only in `fedhera_agg: prism` and the three stage flags, and from cp10_fedhera_prismagg_m1.yaml
only in `fedhera_tiers: native` (tests/test_prism_r.py).

**Success (pre-registered):** pooled validation score of fedhera_prismagg_m2 minus that of fedhera_m2 > 0 (no margin),
AND fedhera_prismagg_m2 has no collapse.

## B1b: FedPRISM at FedHera M2's byte budget

The frozen S2 method, unchanged except the LoRA rank r in {32, 64}: same depth tiers (6/9/12 in main, 3/6/12 in
budget_3_6_12), same allocation, estimator, temporal stage, flags, seeds and schedule.

- **Alpha:** alpha = r (32, 64), so alpha / r = 1, the same LoRA scaling as alpha 16 / r 16 in every other arm.
- **Implementation:** `prism_lora_r` / `prism_lora_alpha` (algorithms/engine/ffm_prism.py) build the model with
  `utils/lora_rank.model_setup_rank`, which replicates the original `model_setup` (never modified) with the given rank
  and leaves the global torch RNG exactly where `model_setup` leaves it; so data order, client schedule and dropout
  streams are those of the r16 run of the same seed (paired). Only the initial LoRA A factors differ (other shape).
  At r = 16 it is identical to `model_setup` (state dict and RNG; test_model_setup_rank_no_mocks, real transformers
  4.31 and the installed peft, no mocks).
- **Configs:** identical to cp10_fedprism.yaml except `prism_lora_r` and `prism_lora_alpha` (test).

**Bytes, analytic** (fp32; utils/lora_rank.py; FedHera at its tier TARGETS: the logged per-client ranks come from
water-filling with safety 1.1 and can differ, so the report compares against the LOGGED M2 bytes):

| per client | low | mid | high | expected per client (RoC 6:3:1) |
|---|---|---|---|---|
| FedHera M2 up = down (r_tot 32 / 48 / 64) | 4,718,592 | 7,077,888 | 9,437,184 | 5,898,240 |
| FedPRISM r64 main, up (6 / 9 / 12 layers) | 4,718,592 | 7,077,888 | 9,437,184 | 5,898,240 (= M2) |
| FedPRISM r64 budget, up (3 / 6 / 12) | 2,359,296 | 4,718,592 | 9,437,184 | 3,774,874 (0.64 x M2) |
| FedPRISM r32 main, up | 2,359,296 | 3,538,944 | 4,718,592 | 2,949,120 (0.50 x M2) |
| FedPRISM r32 budget, up | 1,179,648 | 2,359,296 | 4,718,592 | 1,887,437 (0.32 x M2) |
| FedPRISM r64, down (all 12 layers, any tier) | 9,437,184 | 9,437,184 | 9,437,184 | 9,437,184 (1.60 x M2) |
| FedPRISM r32, down | 4,718,592 | 4,718,592 | 4,718,592 | 4,718,592 (0.80 x M2) |

So **r64 meets M2 in upload** (equal per tier in main, below in budget_3_6_12), as required. **Its download exceeds
M2's:** per client by +100% (low tier), +33% (mid), 0% (high), and by +60% in expectation over the RoC 6:3:1 tiers
(9.44 vs 5.90 MB per client per round; per round x the 10 selected clients). Up + down together, at the targets,
r64 is 1.30 x M2 in main and 1.12 x M2 in budget_3_6_12; r32 is 0.65 x and 0.56 x. The report prints the logged
values per round and per tier.

**Memory:** one 3-step profile of the r32 / r64 client (`RANKS="32 64"`, scripts/sbatch/resources_profile.sbatch),
checked against the tier budgets with the 5% tolerance of docs/RESOURCES.md.

**Success (pre-registered), for each r in {32, 64} separately:** pooled validation score of fedprism_r{r} > that of
fedhera_m2 (no margin), AND fedprism_r{r} has no collapse.

## B4 update (candidate set and the communication rule)

The B4 candidate set becomes {FedPRISM r16, FedPRISM r32, FedPRISM r64, FedHera + PRISM, FedPRISM-R}. The B4 rule
keeps everything already planned (pooled validation over main + budget_3_6_12 + k5, dev seeds 0-4, no collapse,
per-tier memory <= the tier budget, ties < 0.001 go to the simpler method) and adds: communication per round <=
FedHera M2's.

**Recorded (Yasmeen, 2026-12-19, before the B1 / B1b runs were evaluated): "communication <= M2" counts UPLOAD
bytes.** B4 rule: bytes up per round (sum over the selected clients, mean over rounds and seeds) <= FedHera M2's, in
each setting. Download is reported in full, next to it, and the report adds an accuracy-vs-total-bytes (up + down)
table; neither download nor total enters the rule. Under this rule r64 is admissible at M2's targets (upload = M2 in
main, 0.64 x in budget_3_6_12); its download (1.6 x M2 per client in expectation) is reported, not penalised.

## B4 recorded (2026-12-20, CP-10d 0036; provisional since 0037)

Provisionally FedPRISM = **FedHera + PRISM** (`fedhera_prismagg_m2`). Reason: B1 SUCCESS (+0.0084 pooled validation over FedHera M2, no
collapse, upload 1.00x M2); B1b NOT MET for r32 (-0.1180) and r64 (-0.2699, collapse). The record is
docs/B4_RECORD.json, and the report it rests on is docs/b4/prism_r_report.txt (sha256 in the record). Stage D:
docs/STAGE_D.md.

## B4 full pool (pre-registered 2026-12-20, CP-10d 0037, before the runs exist)

The decision above used main + budget_3_6_12 at dev seeds 0-2; the B4 rule's pool is main + budget_3_6_12 + k5 at dev
seeds 0-4. The missing runs (fedhera_m2 and fedhera_prismagg_m2 in every group, fedprism r16 in k5 if missing) are
listed by `python scripts/analysis/b4_pool_submit.py log/` (writes submit_b4_pool.sh: every line
`bash scripts/sbatch/submit_cp10.sh ... TIME=07:00:00 PACK=1`, the device model of each group's existing runs).
**Rule: the decision stands iff the full-pool gain of fedhera_prismagg_m2 over fedhera_m2 (validation, last-10 mean per
run, mean over the 15 runs) is > 0 and fedhera_prismagg_m2 has no collapse; otherwise FedPRISM r16 (frozen S2) is the
method.** Computed by `prism_r_report.py log/ --b4-full-pool --json b4_full_pool.json`; recorded once by
`record_b4.py --finalize --full-pool b4_full_pool.json`. Stage D runs only after that.

## Commands

```
./submit_prism_r.sh            # plan: device model per group, packing, time limits (1.5 x measured, >= 4 h), GPU hours
./submit_prism_r.sh --go       # the same, then submits (you run it)
RANKS="32 64" TIME=$(scripts/sbatch/time_from_job.sh <Stage A profile job> 2) GPU=L40S \
  scripts/sbatch/submit_gpu.sh scripts/sbatch/resources_profile.sbatch      # r32 / r64 memory
python scripts/analysis/prism_r_report.py log/                              # after the runs: tables and verdicts
python -m pytest -q tests/test_prism_r.py tests/test_resources.py
```
