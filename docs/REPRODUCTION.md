# Reproduction of the Fed-HeLLo paper number (CIFAR-100, 10/1.0, RoC 6:3:1)

Diagnostic track. Nothing here is a result for the FedPRISM vs Fed-HeLLo comparison, and nothing here is used to
choose a method. All numbers are as reported by Yasmeen (results logs of 2026-12-13 and 2026-12-14); none was
computed in the patch that wrote this file.

## Target
Fed-HeLLo paper (TNNLS 2025), Table II, CIFAR-100, ViT-base, 100 clients, 10 per round, 500 rounds, 1 local epoch,
LoRA rank 16, as transcribed in Yasmeen's log:

| RoC | IID | 20/1.0 | 10/1.0 | avg |
|---|---|---|---|---|
| 6:3:1 | 86.50 | 82.57 | 78.49 | 82.52 |
| 1:1:1 | 87.11 | 84.64 | 79.76 | 83.84 |

The original `main.py` reports `best_result` = best test accuracy over all rounds (test evaluated every round).
Still to confirm from the paper text: which Table II row and allocation variant gives 78.49, and that the reported
score is the best over rounds.

## r500, seed 0 (CP-10 protocol, sparse evaluation)
Fed-HeLLo last-10 72.59, best 75.34: the metric accounts for about 2.8 of the 5.9-point gap to 78.49. FedPRISM v1
best 77.84, no-Kalman best 77.64. r500 runs use sparse evaluation, so their "best" is a max over the evaluated rounds
only and is NOT comparable with the paper metric.

r500 baselines, 3 seeds, last-10 (2026-12-14): Fed-HeLLo 71.31; differences to Fed-HeLLo: no-Kalman +1.93 +- 0.57,
FedAvgM m05 +1.73, m09 +0.41. FedPRISM arm pending (waits for the S2 / S2b / S2c choice).

## Audit ladder (setting repro_audit: paper config, 500 rounds, RoC 6:3:1; seed 0; NVIDIA L40S; test every round)

| rung | change | best over rounds | last-10 | step (best / last-10) |
|---|---|---|---|---|
| A original | original code path | crashed (see below) | - | - |
| B engine | our engine, equivalence path | 67.16 | 65.69 | - |
| C private | + private client schedule | 69.51 | 66.34 | +2.35 / +0.65 |
| D freezefix | + fix_freeze_match | 76.06 | 73.87 | +6.55 / +7.53 |
| E holdout | + 5,000-image hold-out, RNG isolation | 72.90 | 70.50 | -3.16 / -3.37 |

Reading (one seed each, so every step includes seed-to-seed noise of unknown size):
- The hold-out costs about 3.2 points (D to E): 45,000 instead of 50,000 training images and a different partition.
- The freeze fix adds about 6.5 points (C to D, best). With the original substring-match freeze, layers the
  allocation assigns are partly left untrained (CP-0 issue 4.7).
- D, best over rounds, is 2.43 below 78.49.
- B (67.16) is 11.3 below the paper. CP-8 showed B equal to the original engine on the tiny configuration; whether it
  equals A at full scale is what rung A checks. If A also lands near 67, the released code with the paper's config
  does not reach the published 78.49 on this seed, and the freeze behaviour is the largest single difference found.
  This is not concluded before A has run.

### Rung A crash (job 6825536) and fix (patch 0013)
`cp10_paper_a_original.yaml` (0011) set `method: ffm_fedavg_depthffm_fim`. main.py dispatches on `method:
ffm_fedavg` plus `model_heterogeneity: depthffm_fim`, so no branch ran and line 92 raised NameError on metric_keys.
Fixed: rung A now uses the paper config's own values (ffm_fedavg, depthffm_fim), so it runs the original code path
unchanged. main.py now raises a clear ValueError for an unknown method or model_heterogeneity (no valid config is
affected). New checks:
- `tests/test_repro_audit_smoke.py::test_repro_audit_configs_dispatch` (fast, runs anywhere): every audit arm resolves to a
  method main.py dispatches; rung A equals the paper config except round (500) and heterogeneous_group (6:3:1), and
  has no prism_* or fix_* key.
- `tests/test_repro_audit_smoke.py::test_repro_audit_arm_one_round`: 1 round of every rung through main.py on a tiny setup (CPU).
- GPU smoke on Aoraki: setting `repro_audit_smoke` (each rung with round 1).

## Pre-registered: paper-protocol runs (2026-12-14, before any of them is run)
Proposed by Yasmeen, recorded here before the runs:
1. Protocol: the paper's (config above; 500 rounds; IID, 20/1.0 and 10/1.0; RoC 6:3:1 and 1:1:1), with NO hold-out
   and test evaluated every round.
2. Run only after the method is frozen (the S2 / S2b / S2c selection in docs/PRISM.md); no selection, tuning or
   choice of any kind is made on these runs.
3. Same fix flags for every arm, as in all our comparisons. The original code path (rung A) is reported next to
   them as the published-code reference for Fed-HeLLo.
4. Metric for claims against the published numbers: the paper's best-over-rounds test accuracy, for every arm.
   The claim requires the bootstrap 95% CI lower bound of FedPRISM to exceed the published value + 1.0 point.
5. Our own pre-registered claims (docs/PRISM.md) stay on the last-10 mean; both metrics are reported everywhere.
6. Seeds: to be fixed in this section before the runs (proposal: 0-2, as r500), with no optional stopping.

## CIFAR-100 dataset facts (validation_6844639, V6b; the same for every arm, not a property of the code)
Exact pixel duplicates in the HF `cifar100` splits, as reported by the V6b checker on Aoraki (2026-12-16):
- 2 duplicate images inside the test split;
- 10 training images equal a test image exactly;
- the development validation hold-out (5,000 training images, fixed seed) contains 1 image equal to a test image and,
  in the first checker run, 3 images whose identical copies are in a client's training data (index-level check
  pending, docs/VALIDATION.md "Job validation_6844639").
Every arm trains and evaluates on the same splits, so these duplicates affect all arms alike; they are reported in the
paper as dataset properties. The confirmation runs use no hold-out.
