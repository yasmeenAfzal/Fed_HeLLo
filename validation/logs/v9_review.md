# V9 independent review, verbatim (2026-12-15)

Reviewer: a fresh general-purpose Claude agent with no project context, given only docs/PRISM.md and the source
(prompt in docs/VALIDATION.md V9). It was told not to modify any file. Its report follows unedited.

---

## Review of FedPRISM (S2): server step, leakage, fairness between arms, statistics

**Bottom line:** the S2 server step in code matches the frozen specification. I found no test-set leakage in the confirmation path. The one real fairness problem is the `fedhello_original` arm, which differs from every other arm in more ways than the method itself (finding 1). The other findings are small or are notes.

### Findings

1. **MAJOR: the `fedhello_original` arm differs from every other arm in four ways besides the method.** The spec allows this ("its own global schedule, freeze and LR handling", PRISM.md:974-978). But it means the primary comparison S2 − fedhello_original measures the method plus the items below.
   - **(a) Freeze bug that dilutes its averages.** The original solver freezes by substring match (`any(str(nd) in n for nd in no_weight_lora)`, local_solver.py:52-56). So if a client does not train layer 1, layers 10 and 11 are also trained with lr = 0. Those layers are still uploaded, because the upload test is on the exact layer index (ffm_fedavg_depthffm_fim.py:212-215). Their delta is exactly zero, and `average_lora_depthfl` counts it in the denominator (global_aggregator.py:45-57). This is a systematic handicap, a bias against the baseline and not just extra noise. `fedhello_fixed` (exact freeze, ffm_prism.py:195-236) does not have it.
   - **(b) Different clients each round.** The original picks clients with `np.random.choice` (ffm_fedavg_depthffm_fim.py:190). Every other arm uses the private generator `make_generator(pseed, t, 'schedule')` (ffm_prism.py:417-421; ffm_fedhera.py:187-191). So its pairs do not share clients. This adds variance, not bias.
   - **(c) Training RNG not isolated, contrary to the spec text.** The spec says test is evaluated "EVERY round for every arm (`prism_eval_schedule: every`, RNG-isolated)" (PRISM.md:971). The original's `test_vit` call (ffm_fedavg_depthffm_fim.py:261) and its FIM pass (:148-152) draw from the torch RNG without restoring it. The fedprism engine restores the state around both (ffm_prism.py:361-373 and :522-542). `cp10_runs.is_paired` returns True for original runs unconditionally (cp10_runs.py:64-65), so this is never flagged.
   - **(d) Endpoint read at 3 decimals.** Its endpoint is parsed from exp_log.txt at 3 decimals (cp10_runs.py:111, 132-136); every other arm uses full float. The error is at most 5e-4 per round, so this is minor and declared.
   - **(e) No partition hash.** The original logs no `partition_sha256`, so V6 cannot confirm its data split. By reading the code, though, the split is identical: the seeded `np.random` state is the same at `load_partition` in all three engines.

2. **MINOR: the t-gate critical values are rounded.** The spec asks the statistic to exceed "the 0.95 quantile of t with n − 1 df" (PRISM.md:1022-1023). `_T95` (utils/prism.py:284-285) stores 3-decimal roundings. I checked them against `scipy.stats.t.ppf(0.95, df)`:
   - df 10: 1.812 vs 1.8125, slightly liberal.
   - df 12: 1.782 vs 1.7823; df 14: 1.761 vs 1.7613, slightly liberal.
   - df 4: 2.132 vs 2.1318; df 8: 1.860 vs 1.8595; df 17: 1.740 vs 1.7396, slightly conservative.

   The gate decision can differ only when t falls within about 5e-4 of the exact quantile.

3. **MINOR: the Holm family can shrink below 4.** The spec asks for Holm "across the 4 confirmation settings" (PRISM.md:983-985). `holm()` (significance.py:91-98) adjusts only over the non-None p-values. A setting with fewer than 2 valid pairs gets p = None (significance.py:62-63, 197), so m drops below 4 and the correction becomes less strict. The verdict does not warn when this happens.

4. **MINOR: a zero-variance case passes the t-test automatically.** `t_one_sided` returns p = 0.0 when every paired difference is identical and positive (significance.py:65-66). That clears the Holm step for free; the CI and margin checks still apply.

5. **NOTE: an extra "pooled" verdict is printed in confirmation mode.** `--confirmation` prints a pooled-over-settings row with a SIGNIFICANT / NOT SIGNIFICANT verdict and an unadjusted p (significance.py:200-202, 249-251). The Confirmation section does not pre-register a pooled claim, so it could be mistaken for one. Also, nothing corrects across the 2 primary and 4 secondary comparisons. That matches the spec's wording ("one Holm family over the 4 settings per primary comparison", PRISM.md:985).

6. **NOTE: the spec labels `fedhello_fixed` as an ablation but makes it primary.** It is "(ablation)" in the arm list (PRISM.md:979) and one of the two comparisons in the primary family (PRISM.md:983). The code treats it as primary (significance.py:50, 210).

7. **NOTE: the head rule differs from spec item 8, but only when `aggregate_head` is true.**
   - The spec says the head gets a "plain average over the clients that uploaded it" (PRISM.md:1034).
   - The engine never puts head keys into `local_updates`; it copies only keys containing 'lora' (ffm_prism.py:466-470). So the head path inside `prism_average_lora` (global_aggregator.py:366-374) never runs.
   - With `aggregate_head: true`, the engine applies a sample-weighted average instead (ffm_prism.py:505-508), as section 0008 of the doc says.
   - In the confirmation (`aggregate_head` false) the head never changes in any arm, which matches the spec.

8. **NOTE: "previous round's A" is read as "last round with contributors".** Spec item 6 says "the previous round's A" (PRISM.md:1020). `prev_z` is not touched in a round where the layer has no contributors (utils/prism.py:393-402). The next cosine is therefore taken against the last round that had contributors. The spec does not settle this case.

9. **NOTE: the precision config is not in the tree.** All arms are launched with the same `accelerate_single_gpu.yaml` (cp10_pack.sbatch:56, 82), so precision is identical across arms. That file is not in the repository (only `accelerate_default_config.yaml`, fp16 with 4 processes), so I could not confirm fp16. The sbatch exits with code 2 if the file is missing.

10. **NOTE: FedHera differences that are part of its method, as declared.**
    - It weights by sample count n_i/Σn even though the config says `weighting: uniform` (ffm_fedhera.py:286-292).
    - It trains all 12 layers at reduced rank.
    - M2 uploads about 4× as much.

    Everything else is shared with the fedprism-engine arms: data split, client schedule, solver, LR handling, evaluation, RNG isolation, and head regime.

### Checked and consistent

- **S2 server step, items 1-8**, in `PrismLayerState.step`, `kalman_update`, `lambda_star`, `s1_factor`, `s2_gate` and `prism_average_lora`:
  - no-contributor rule (P ← P + Q, nothing applied; `coast` is off);
  - w3 / wh weights, with ω = 1/|S_t| over all selected clients;
  - statistics only when |C_j| ≥ 2, EMA starting at the first observation, per-tier denominator rule (not updated below 1), and the sigma2_tier-then-pooled choice for s2;
  - bias b and λ* with the relative guard, λ = 0 before the first statistics;
  - S1 value (1 when ‖A‖ = 0; A returned when |C_j| < 2);
  - gate window of 20, at least 5 values, and the sd = 0 rule;
  - Kalman initialisation, R from the pooled σ², K floor kmin, Q_raw using P_prev and Q clamped at 1e-3·R, trust scaling, x stored as float32, and the filter running whatever the gate says;
  - applying the result to each tensor of the layer;
  - the layer vector is the q/v lora_A and lora_B of block j in float64, with LoRA targets ["query", "value"] (utils/model_utils.py:28).
- **The confirmation configs inherit the right settings.** `confirm_*` inherit main, budget_3_6_12, k5 and r500, with hold-out 0, test every round and RNG isolation. The FedPRISM arm uses the same flags as `main/cp10_fedprism.yaml` (adaptive, Kalman, s2, uniform, `prism_alloc` prism).
- **Shared settings are the same for every arm:** rounds, tau = 1, batch size 128, local_lr 0.01 (the original's decay quirk, which runs once at t = 0, is in all three engines), layer budgets, 100 clients, clients per round, fix flags, and the head regime.
- **Identical data split for all arms.** The 100-image FIM sample is drawn from the training set and removed from it before partitioning (data_pre_process.py:185-191). The partition uses RandomState(2), after the same seeded `np.random` draw in every engine.
- **No test-set leakage found.**
  - The FIM sample and the hold-out come only from training indices, and the hold-out is removed before both the FIM draw and the partition (ffm_prism.py:111-144).
  - Test accuracy feeds only logging and `best_test_acc`.
  - Allocation scores, gate and filter use only the client updates.
  - `select_cp10.py` decides on validation only and prints test accuracy after the choice (lines 192-210). The no-collapse rule uses val_stats.
- **The arm-side RNG is kept aligned.** The FIM pass in the Fed-HeLLo arms of the prism engine restores the torch CPU and CUDA RNG when the schedule is private (ffm_prism.py:361-373). FedHera's adapter installation and its round-0 initialisation do not consume the global RNG.
- **significance.py follows the protocol:** margin ≥ 0.010; one-sided paired t; percentile bootstrap with 10,000 resamples and seed 0; CI lower bound > 0; Wilcoxon reported but not used in the verdict; settings and seeds 5-9 (r500: 5-7) fixed under `--confirmation`; pairs require both runs complete and the same exact device model; S2 is named `fedprism_s2` through `canonical_arm`; the secondary comparisons are FedAvgM m05/m09 and FedHera M1/M2.
