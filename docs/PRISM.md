# FedPRISM experiment record and pre-registration

This file is written before the runs it describes. Results are added below each plan only after the runs, from
`scripts/analysis/compare_cp10.py`, with the log paths it prints. All results are reported whatever they show.

## CP-10 (seed 0): first FedPRISM vs Fed-HeLLo result

Setting: CIFAR-100, ViT-base, bone prior, pathological pat-10, 100 clients, 10 per round, RoC 6:3:1 with layer
budgets 6/9/12, 100 rounds, seed 0, fp16. Every arm: fix_freeze_match on, fix_lr_decay off (constant LR 0.0099),
prism_schedule private (same clients every round). No validation hold-out. Configs:
`config/experiments/fedprism_cp10/cp10_*.yaml` (setting label `main_noholdout` in compare_cp10.py).

Result as reported by Yasmeen on 2026-12-09 from compare_cp10.py (pairing OK), mean test accuracy of the last 10
rounds:

| arm | mean of last 10 rounds |
|---|---|
| FedPRISM | 0.5982 |
| FedPRISM without Kalman | 0.5739 |
| Fed-HeLLo | 0.5556 |
| Fed-HeLLo + FedAvgM (momentum 0.9, server_lr 1.0) | 0.0210 (diverged) |

Pre-registered rule: a gap of at least +1 point over Fed-HeLLo leads to confirmation with more seeds and to the
settings where the margin is expected to grow. The gap here is +4.26 points (0.5982 - 0.5556), so CP-10b follows.

## CP-10b plan (pre-registered, 2026-12-09)

Unchanged from CP-10: fix_freeze_match on, fix_lr_decay off, prism_schedule private, fp16, FedPRISM settings at the
engine defaults (none tuned).

**Validation split.** 5,000 training images (50 per class) are held out, chosen from the original CIFAR-100
training indices with a fixed generator (seed 0, purpose 'validation'), so the set is the same for every arm and
every seed; its index hash is in each run_manifest.json. `val_acc` is logged in eval.jsonl next to `test_acc`.
Nothing is tuned in CP-10b. Any later tuning uses val_acc only, never test_acc.

Because the hold-out changes the training set, the CP-10 seed-0 runs (no hold-out) are not pooled with CP-10b runs.
Seed 0 of the main setting is re-run with the hold-out for all five arms.

**Arms.**
1. fedprism
2. fedprism_nokalman
3. fedhello
4. fedhello_fedavgm_m05: momentum 0.5, server_lr 0.5
5. fedhello_fedavgm_m09: momentum 0.9, server_lr 0.1

For both FedAvgM variants, server_lr = 1 - momentum, fixed a priori and not tuned on test, so the long-run step
equals plain averaging. They replace the CP-10 FedAvgM arm (0.9, 1.0).

**Runs.**
- Main setting (`main/`): seeds 0, 1 and 2, all five arms.
- Margin settings, seed 0, all five arms:
  - (a) `budget_3_6_12/`: layer budgets 3/6/12 instead of 6/9/12.
  - (b) `k5/`: 5 clients per round instead of 10.
  - (c) `r500/`: the main setting at 500 rounds (paper length; FIM refresh every 50 rounds from round 50).

**Pre-registered expectation.** The FedPRISM - Fed-HeLLo gap grows with budget unevenness (setting a) and with
fewer clients per round (setting b), relative to the main setting at seed 0.

**What will be reported**, per setting:
- mean ± sd over seeds of the mean test accuracy of the last 10 rounds (and of val_acc);
- the paired per-seed difference against Fed-HeLLo;
- the rounds each arm needs to reach Fed-HeLLo's mean-last-10 test accuracy of the same seed;
- the pairing checks (same clients, flags, data sizes and validation set).
Settings a, b and c have one seed, so their gaps are single paired differences, reported as such.

**Proposed reading of the seed check (to be confirmed by Yasmeen before the runs).** The main-setting result is
called confirmed if the mean paired difference over seeds 0 to 2 is at least +1 point and FedPRISM is ahead of
Fed-HeLLo in each seed.
