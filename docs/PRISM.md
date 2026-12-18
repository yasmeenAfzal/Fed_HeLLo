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

## CP-10b results (2026-12-10)

Reported by Yasmeen from `scripts/analysis/compare_cp10.py` on Aoraki (L40/L40S, env fedhello). Metric: test
accuracy, mean of the last 10 rounds. Pairing checks: OK in every setting.

| Setting | Seeds | FedPRISM - Fed-HeLLo | no-Kalman - Fed-HeLLo | FedAvgM m0.5/lr0.5 | FedAvgM m0.9/lr0.1 |
|---|---|---|---|---|---|
| main (budgets 6/9/12, 10 clients/round, 100 rounds) | 0,1,2 | **+0.064 ± 0.016** (+4.9/+8.0/+6.3) | +0.035 ± 0.011 | +0.015 (n=2, seed 2 missing) | -0.058 |
| k5 (5 clients/round) | 0 | **+0.082** | +0.039 | +0.040 | -0.155 |
| r500 (500 rounds) | 0 | **+0.027** (0.7527 vs 0.7259) | +0.023 | -0.014 | -0.012 |
| budget_3_6_12 | 0 | **-0.170** (0.2573 vs 0.4275) | +0.004 | +0.014 | -0.327 |

Absolute (main, 3 seeds): FedPRISM 0.557 ± 0.032, no-Kalman 0.528, Fed-HeLLo 0.493, FedAvgM m05 0.523, m09 0.436.
Rounds to reach Fed-HeLLo's final accuracy (r500): FedPRISM 231, no-Kalman 229, Fed-HeLLo 300.
CP-10 seed 0 without hold-out (job 6799918, `main_noholdout`): PRISM aggregation overhead about 0.2% of round
time; 0.81 GPU h per arm for 100 rounds.

### Status against the pre-registration
- **Main: CONFIRMED.** The mean paired gap is at least +1 point over seeds 0 to 2, and FedPRISM is ahead in every
  seed.
- **(b) The gap grows with fewer clients per round: supported** (seed 0 only): +0.082 at 5 clients against +0.064
  (mean of 3 seeds) at 10.
- **(a) The gap grows with budget unevenness: REFUTED for full FedPRISM.** At budgets 3/6/12 FedPRISM is 17.0 points
  BELOW Fed-HeLLo (0.2573 vs 0.4275). FedPRISM without the Kalman stage is level with Fed-HeLLo (+0.004), so
  the failure is in the Kalman stage, and the pre-registered expectation does not hold for the method as
  specified. This result stands as recorded whatever a later fix achieves; a fixed method is a new method and
  is re-run on every setting.
- FedPRISM (Kalman) ahead of server momentum: supported in main and k5. The FedAvgM variants were fixed a priori
  (server_lr = 1 - momentum).
- The main seed-2 run of FedAvgM m0.5 is missing; its cause is being checked (see CP-10c).

## CP-10c (planned, nothing run yet)
1. Diagnose the budget_3_6_12 Kalman failure from the existing logs (`scripts/analysis/diagnose_kalman.py`).
2. One fix, applied to all settings, any choice made on val_acc only; then every setting is re-run.
3. Name clash: "FedPrism / FedPRISM / Fed-PRISM" is used by three 2026 papers; choose a new name before writing.

### CP-10c diagnosis plan and proposed fix (written before the diagnosis output is seen)

**Evidence already in hand (Yasmeen's CP-10b table).** The fixed-weight server EMA, FedAvgM m0.9/lr0.1, also
fails at budgets 3/6/12 (-0.327) and is weaker in main (-0.058), while the lighter m0.5/lr0.5 is fine (+0.014).
Each round it applies 0.1 of the new update plus 0.9 of the old applied step. That makes it the same kind of
smoother as a Kalman stage held at a gain of 0.1 (K_min is 0.2). So heavy temporal smoothing of LoRA updates hurts most where each layer
has few contributors per round. This favours the lag family (H1, H4, and H5 below) over clipping (H3), but the
logs decide.

**Hypotheses and fixed thresholds:** see the header of `scripts/analysis/diagnose_kalman.py` (H1 over-smoothing,
H2 stale x, H3 clipping, H4 Q collapse, H5 step shrinkage). H5 needs `applied_norm`, which runs from this patch
on log (with `innov_norm`, `x_norm`, `P_pred`, `Q_raw`); for the CP-10b runs the script reports it as not logged.

**Proposed fix (one, for every setting): innovation-consistency fading memory** (the standard adaptive "fading
memory / strong tracking" Kalman filter). The filter's own model predicts the innovation size:
E||A - x||^2 = P_pred + R. When the observed innovation is larger, the model is lagging, and the prediction
variance is inflated by phi = max(1, ||A - x||^2 / (P_pred + R)) before the gain is computed:
K = max(phi P_pred / (phi P_pred + R), K_min). When innovations are as predicted, phi = 1 and the filter is
unchanged, so the main-setting behaviour is kept wherever the noise model holds. When the target drifts faster
than Q allows (H1, H4), after a long gap (H2), or when x grows large against A (H3, H5), the gain rises towards
1, i.e. towards no-Kalman, which is level with Fed-HeLLo at 3/6/12.
- No per-setting choice. The only choice is whether to use it at all (phi as above, or phi = 1, today's filter).
  That choice is made on val_acc, pooled over all settings, never on test_acc.
- It will be implemented behind `prism_kalman_fading` (default off), so the regression and equivalence tests
  are unaffected. If adopted, the fixed method is re-run on every setting and the CP-10b numbers above stay as the
  record of the original method.
- If the diagnosis instead shows that none of H1 to H5 holds, this proposal is withdrawn and the diagnosis is
  revisited before anything is run.

### CP-10c diagnosis result (Yasmeen, 2026-12-10, diag_cp10c.txt, seed 0)
H1 to H4 NOT SUPPORTED: the filter internals are nearly identical in main and budget_3_6_12 (K mean 0.331 vs
0.328, K at K_min 0.290 vs 0.308, R/P_pred 1.86 vs 1.86, clip 0 vs 0, layer C=0 fraction 0 vs 0.003, longest gap
1). H5 could not be tested (applied/A not logged). Trajectory: budget_3_6_12 FedPRISM is at 0.017 test accuracy
at round 10 (about chance) against 0.105 for no-Kalman; in main the two are level (0.112 vs 0.113). Budget
FedPRISM is slow from the start and still rising at round 100 (0.277): lag, not divergence.
Consequence: the fading-memory fix is not justified (its trigger, innovation against prediction, is the same in
both settings) and is on hold, not implemented.

### What the Kalman stage acts on (from the code, `prism_average_lora` and `PrismLayerState.step`)
- **Filtered:** for each transformer block j, ONE vector: the lora_A and lora_B deltas of the query and value
  LoRA modules of that block, flattened and concatenated (4 tensors). One filter per block, so lora_A and lora_B
  share the same scalar K, R, P and Q.
- **Not filtered:** the classifier head, LayerNorm, biases, embeddings and every frozen base weight. The base
  weights and LayerNorm are not trainable. The classifier head (`modules_to_save`) is trained locally but
  never uploaded (only keys containing 'lora' are uploaded; CP-0 4.8, the same for every arm), so the server's
  head stays at its initial value and the plain-FedAvg path for it receives nothing. `rounds.jsonl` now logs
  `head_change_norm` each round to confirm this. The head is therefore not a candidate cause of the near-chance
  accuracy at round 10, and it is identical across arms.
- **Space:** factor space. The filter acts on the deltas of A and of B separately as coordinates of one vector,
  not on the product dW = B A. A lag in A and a lag in B therefore compound in the product.
- **What x is:** the filtered estimate of this round's aggregated layer UPDATE (a velocity-like quantity), not of
  the parameters. The server applies global += x (times the trust-region scale). With K near K_min, x is close to
  an exponential average of past aggregated updates.
- New per-factor logs (`layers.jsonl` field `factors`, separately for lora_A and lora_B): ||applied||/||A||,
  ||x||/||z|| (z = A, the measured update), cos(A_t, A_t-1) and cos(applied_t, A_t); K is in the layer record
  (shared by both factors).

### Diagnostic runs (diagnostic only, never results)
`config/experiments/fedprism_cp10/diag_main/` and `diag_budget_3_6_12/`: 30 rounds, seed 0, fedprism and
fedprism_nokalman. Labelled `diag_*` by compare_cp10.py, so they are never pooled with result settings.

## CP-10d (2026-12-11)

### Findings from the diagnostic runs (diag_cp10c_v3: 30 rounds, seed 0, RTX PRO 6000)
Numbers from Yasmeen's `diagnose_kalman.py` output (diag_cp10c_v3.txt).
- H1 to H6 are NOT supported. K mean about 0.50, R/P_pred about 1.0, no clipping, no Q collapse, coverage gaps of
  at most 1 round.
- Consecutive aggregated updates are almost orthogonal: the median cos(z_t, z_t-1) is 0.01 to 0.07 in the Kalman arm
  and -0.04 to -0.08 without Kalman, for both LoRA factors and in both settings. The premise of the random-walk
  state model, a slowly varying update, does not hold in this regime.
- So the temporal stage acts as (a) a uniform step shrinkage, ||applied||/||A|| = 0.52 to 0.65 in BOTH settings,
  and (b) the injection of a stale, nearly orthogonal component, cos(applied, z) = 0.81 to 0.89.
- The same seed on RTX PRO 6000 and on L40S gives very different budget_3_6_12 trajectories (round 30: 0.174 vs
  0.135 with Kalman; 0.195 vs 0.253 without). Single-seed budget results are not reliable; budget_3_6_12 needs at
  least 3 seeds before any effect size is claimed, and every arm of a comparison must share the GPU type.
- Single-class collapse (test accuracy exactly 0.010) recurs in the budget Kalman arm (rounds 6 and 7); in main
  BOTH arms dip to 0.011 at round 3, so that dip is not specific to the Kalman stage.
- The classifier head is never uploaded and never changes (maximum change 0.0) in every arm.

**Plain statement.** The temporal Kalman stage, as specified, is not supported by the data. Its benefit in the main
setting may be explained by the effective step size alone. This is tested by the step-matched control below, not
assumed.

### Step-matched control (patch 0007a)
`server_step` (default 1.0, the current behaviour; available to every arm) multiplies the aggregated LoRA update
before it is applied and before any FedAvgM step: theta <- theta_old + server_step * (aggregate - theta_old).
New arms, in `main/` and `budget_3_6_12/`:
- `fedprism_nokalman_step055`: FedPRISM without Kalman, server_step 0.55;
- `fedhello_step055`: Fed-HeLLo, server_step 0.55 (symmetry).
0.55 is fixed a priori as the median ||applied||/||A|| measured above; it is not tuned. Question answered: is
FedPRISM's gain over no-Kalman only a smaller step? If fedprism_nokalman_step055 matches the Kalman arm, yes.

From this patch on, evaluation in the CP-10 settings also logs the number of distinct predicted classes, the
predictive entropy and the logit norm (`test_stats` / `val_stats` in eval.jsonl); the accuracy is computed by the
same loop and is unchanged (tested).

### Efficiency (patch 0007c): faster, results unchanged
- **Packing.** `PACK=1 scripts/sbatch/submit_cp10.sh` runs the arms of one (setting, seed) group concurrently on
  one GPU, one process per arm (`cp10_pack.sbatch`). Memory guard: n_arms x 18.5 GB <= 0.9 x GPU memory, checked
  when submitting and again on the node. That gives 2 arms per job on L40S (48 GB) and 4 on RTX PRO 6000 (96 GB):
  5 x 18.5 = 92.5 GB is above 0.9 x 96 GB = 86.4 GB, so a 5-arm group is 2 jobs on the same GPU type. 8 CPUs and
  32 GB host memory per arm; OMP/MKL threads = CPUs / arms; per-arm exit codes in cp10pack_<job>_exit.tsv.
- **Evaluation schedule (every arm, from this patch on).** val every round; test every 5 rounds and in each of the
  last 10 rounds. The final metric (mean test accuracy of the last 10 rounds) is unchanged. Rounds-to-target is
  computed on val (pre-registered). Evaluation saves and restores the torch CPU/CUDA RNG states, because each
  evaluation's DataLoader draws a seed from the torch RNG: without isolation a skipped evaluation would change the
  training data order (shown by a test). The evaluation batch size and precision are unchanged.
- **Staging and timestamps.** The Hugging Face cache is copied to node-local scratch at job start when it is at most
  30 GB and the disk has room (otherwise the shared cache is used and the log says so). `timeline.jsonl` records
  absolute times for engine start, data ready, model ready, each round start/end (with evaluation seconds) and each
  FIM pass; the pack job writes its own job timeline (start, staging done, launches, ends).
- **Unchanged:** training batch size, num_workers, data order, augmentation RNG, seeds, cudnn flags, lr, rounds.
- **Guard test** (`scripts/sbatch/cp10_guard.sbatch`, one GPU per run): main fedprism, seed 0, 3 rounds, alone
  with every-round evaluation, against the same run packed next to Fed-HeLLo with sparse evaluation; train loss and
  global LoRA weights must agree within 1e-6 in every round. It must pass on a GPU type before PACK=1 is used
  for results on that type. Goldens and regression tests stay pinned to L40.
- Every manifest records the GPU name, compute capability, memory, pack size and requested GPU type.
- Runs made before this patch (every-round evaluation, no isolation) are reported as NOT PAIRED with runs made
  after it.

### Temporal-stage candidates S1 and S2 (patch 0007b), pre-registered before any run
Both act on the same per-layer quantity as the current Kalman stage: A = sum_i w_i D_i, the weighted mean of the
contributors' flattened lora_A + lora_B (query, value) deltas of block j (factor space, one vector per layer).
`prism_stage2` (engine flag, default none = current behaviour) selects them; every other flag is unchanged.

**S1, within-round noise shrinkage (primary candidate).** No state across rounds.
  v_t = pooled_dispersion(D_t) * sum_i w_i^2   (same round; the trace of the variance of A under independent
                                                contributions, the R of the Kalman stage without the EMA)
  s_t = max(0, 1 - v_t / ||A_t||^2)            (positive-part James-Stein / Wiener factor)
  applied = s_t * A_t;  with |C_j| < 2 there is no same-round variance estimate and A_t is applied unchanged.
Why: the diagnosis found cos(z_t, z_t-1) of about 0, so a carry-over across rounds has nothing to exploit, while
the measured benefit is consistent with step shrinkage. S1 keeps a shrinkage that is data-driven per layer and per
round, and removes the stale component. Status: a heuristic. Positive-part James-Stein dominates the unshrunk
estimate in mean squared error for a Gaussian mean in dimension >= 3 with known variance; here the variance is
estimated from |C_j| contributors that are not identically distributed, so no such guarantee is claimed.
Flags: `prism_kalman: false, prism_stage2: s1`.

**S2, correlation-gated temporal filter.** The Kalman filter of kalman_v1 runs unchanged in every layer (x, P, Q
stay current). Per layer the server keeps the last <= 20 values of cos(A_t, A_t-1). The gate is open when there are
at least 5 values and a one-sided one-sample t-test rejects mean <= 0 at alpha = 0.05. Gate open: the Kalman output
is applied. Gate closed: the S1 update is applied. Flags: `prism_kalman: true, prism_stage2: s2`.

**Ablation arm.** The existing `fedprism` arm is the Kalman stage as run so far; in this protocol it is called
fedprism_kalman_v1 (config name unchanged, `cp10_fedprism.yaml`).

**Logged per layer and round** (layers.jsonl): s1_factor, s1_var, s2_gate, s2_t (t statistic), s2_n (number of
cosines), s2_applied ('kalman' or 's1'); per round (rounds.jsonl): stage2, mean_s1_factor, frac_s2_gate_open.

**Predictions (written before the runs; each can fail).**
- P1. The mean s1_factor is lower in budget_3_6_12 than in main (fewer contributors per layer, so larger v).
- P2. The S2 gate is open in few layer-rounds (frac_s2_gate_open below 0.1 averaged over rounds 5 to 99), given the
  measured cos of about 0. If P2 holds, S2 behaves almost like S1 and the two should score within noise.
- P3. Risk: when s1_factor is small, S1 slows training (lower val accuracy in early rounds than nokalman). This is
  reported whatever the final score.
None of these predictions enters the selection rule.

### Selection protocol (pre-registered, 2026-12-11, before any S1/S2 run)
- Candidates: fedprism (= fedprism_kalman_v1), fedprism_s1, fedprism_s2, fedprism_nokalman,
  fedprism_nokalman_step055.
- Settings main and budget_3_6_12; seeds 0, 1, 2; 100 rounds; same GPU type for every candidate of one
  (setting, seed) group; the same flags as in 0007c (sparse test evaluation, RNG isolation, val hold-out 5000).
- Score: the pooled mean over the 6 (setting, seed) runs of the mean val accuracy of the last 10 rounds.
- Eligibility: no collapse, i.e. no round with index > 2 (0-based) whose val_stats.n_classes_pred is 1, in any of
  the 6 runs of the candidate.
- Choice: the highest score among eligible candidates. If the best two eligible scores differ by less than 0.001,
  the simpler candidate wins, in the order nokalman, nokalman_step055, s1, s2, kalman_v1.
- Refusal: a missing or incomplete run, a run without val accuracy, or a GPU-type mix within a group gives no
  choice; the missing runs are re-run first.
- Test accuracy is printed only after the choice and is not used for it.
- The chosen candidate becomes "FedPRISM". Every earlier FedPRISM result (CP-10, CP-10b) is re-run with it and
  under the 0007c evaluation flags before it is reported; earlier numbers are not mixed with the new ones.
- The rule is implemented in `scripts/analysis/select_cp10.py` (tested on synthetic runs); its output is the record.

### Head aggregation (section 4): not in this patch
`aggregate_head` is not part of the selection runs and comes in patch 0008. The selection runs keep the current
regime: the classifier head is not uploaded and not aggregated in any arm.

## CP-10d patch 0008 (code + docs; nothing run)

### A. Drift metrics (`prism_drift`, default off; utils/drift.py; logging only)
For each selected client, after each local epoch e, dW_c^e = s (B_e A_e - B_0 A_0) per LoRA module (query, value,
every layer; s = lora_alpha / r = 1), with (B_0, A_0) the global LoRA at the start of the round.
Oracle: the same client from the same start (current global LoRA merged into the base weights, same head), with a
rank-64 LoRA on query and value of all 12 layers (alpha 64, so s = 1, dropout 0.1 as the client), head trainable,
AdamW with the same lr, the same number of local epochs and steps. The torch CPU/CUDA RNG is reset to the client's
starting state for the oracle and restored afterwards, so the oracle sees the same batches, augmentation and
dropout masks, and the run's training is unchanged (bit-identical in the CPU test, `tests/test_cp10d_drift.py`).
Logged per round in drift.jsonl:
- per client and epoch: rel_drift_all = ||dW_c - dW_o|| / ||dW_o|| over all modules; rel_drift_trained over the
  modules of the layers the client trained; cos_all, cos_trained, both norms;
- dispersion[j]: mean pairwise (1 - cos) of the clients' dW_c (last epoch) of layer j, over clients that changed
  layer j; oracle_dispersion[j]: the same for the oracle updates;
- global_drift: 1 - cos and ||dW_g - dW_O|| / ||dW_O||, dW_g the update the server actually applied (after
  server_step / FedAvgM), dW_O = sum_i w_i dW_o,i with the arm's weighting (uniform in CP-10); also per layer;
- agg_err: the same two numbers for dW_g against sum_i w_i dW_c,i (the error of the aggregation itself).
`prism_drift_save_rounds` saves the per-epoch factors (dW = U V, float16) to drift_dw/r<t>.pt.
Cost: every client is trained twice (client + oracle), so local compute roughly doubles and a second model copy is
in GPU memory. The packing guard (18.5 GB per arm) was set without it: run the memory check on a sweep setting
before packing sweep arms. FedHera's code has its own oracle (rank 512, alpha 16, dropout 0, HF Trainer); ours is
our definition and is not meant to reproduce theirs.
Plots and table: `python scripts/analysis/plot_drift.py log/ --out drift_plots/`.

### B. Local-epoch sweep (pre-registered, configs only)
Settings `sweep_E1`, `sweep_E3`, `sweep_E5`, `sweep_E7`: the main setting with tau = E and drift metrics on; seed 0.
Stress variant `sweep_E<k>_lr2x`: the same with local_lr 0.02 (2 x the main 0.01), fixed now, identical for every
arm. Arms: fedhello, fedprism (= S2 from CP-10d 0010, chosen by select_cp10.py), fedprism_nokalman (all candidate arm
files are present, including fedprism_kalman_v1). 100 rounds, the 0007c evaluation flags.
Questions: (1) does global_drift grow with E, and faster for fedhello than for FedPRISM? (2) how much of the global
drift is aggregation error (agg_err) versus client drift (rel_drift_all)? (3) does the ordering of arms by val
accuracy change with E? Reported per E, seed 0 only, so no effect size is claimed from the sweep.
Time limits: no measured run exists for E > 1 with the oracle; plan_cp10_hours.py falls back to its 03:00:00
default and flags it. Measure one round first (e.g. the diag 3-round style run) and pass the time explicitly.

### Head aggregation (section 4): `aggregate_head`
- false (default, and every run so far): each client trains the classifier head locally, but the head is never
  uploaded; the global head stays at its initialisation (head_change_norm 0.0 in every logged round).
- true: every arm uploads its head delta (bytes_up includes it) and the server applies a sample-weighted FedAvg,
  sum_i n_i / sum n * delta_i, after the LoRA aggregation and after server_step / FedAvgM (which act on the LoRA
  update only). Same rule for every arm, including fedhello.
Results under the two regimes are never mixed. aggregate_head is not part of the CP-10d selection runs; a
comparison of the regimes needs its own pre-registration.

### C. FedPRISM-D (design only): see docs/FEDPRISM_D.md. Not implemented until approved.
### D. FedHera baseline plan: see docs/FEDHERA_PLAN.md.

## CP-10d patch 0009: exact GPU device models on Aoraki (code only)
Found by Yasmeen: partition aoraki_gpu_L40 holds NVIDIA L40 (e.g. aoraki18) and NVIDIA L40S (e.g. aoraki31-33)
nodes; select_cp10.py refused main seed 0 (four arms on L40, step055 on L40S). The earlier "GPU type" (L40 vs RTX6000)
was a partition, and the old name match ("L40" in the name) counted L40S as L40, including in compare_cp10.py's
pairing check. From this patch:
- Device model everywhere = exact device name: L40, L40S, RTX6000 (`cp10_runs.gpu_model`). compare, select,
  planner, guard and submit use it.
- `scripts/sbatch/aoraki_gpu_nodes.conf` says, per model, the partition, QOS, memory, the most arms per packed job
  and the sbatch arguments that pin the job to that model's nodes. Shipped: L40 `--nodelist=aoraki18`, L40S
  `--exclude=aoraki18`, RTX6000 none; UNVERIFIED until checked with `scripts/sbatch/gpu_inventory.sh` (sinfo:
  node, GRES, features). Prefer a typed GRES (`--gres=gpu:l40s:1`) or a feature (`--constraint=`) if Aoraki has one.
  `--nodelist` is only for a single node (with several, Slurm allocates all of them).
- Every CP-10 job (pack, arms, guard, memcheck) and the golden/regression jobs check the device on the node and stop
  with exit code 5 before training if it is not the requested model.
- submit_cp10.sh takes GPU=L40|L40S|RTX6000 and refuses a model different from the group's existing paired runs.
  Its check reads only the models on stdout (discovery warnings now go to stderr; they used to leak into the check)
  and ignores NOT PAIRED (pre-0007c) runs. `scripts/sbatch/submit_gpu.sh` pins any other single-GPU sbatch script.
- Packing: at most 2 arms per job on every model. RTX PRO 6000: 4 packed gave about 125 s/round against 42 s
  single (Yasmeen's measurement), about 1.3x throughput, and 4-arm groups took about 2.6 h.
- Planner: models L40 / L40S / RTX6000, measured times by (model, pack size); `--rerun-baselines --chosen <arm>`
  lists the fedhello / fedavgm_m05 / fedavgm_m09 runs (and the chosen arm) that are missing, incomplete or NOT
  PAIRED, pinned to each group's model, for the final comparison after selection.
- CP-1 goldens: the GPU golden's device is recorded in `tests/golden/fedhello_bone_gpu.json` (meta.gpu_name);
  `scripts/sbatch/golden_model.sh` prints its model, step3_equivalence.sbatch pins to it by default, and
  test_regression.py now fails when the device model differs from the golden's.

## CP-10d selection result (2026-12-13) and frozen method (patch 0010)
Source: `select_cp10d.txt` (output of `scripts/analysis/select_cp10.py log/` in Yasmeen's repo root), numbers as
reported by Yasmeen. Pre-registered protocol above; choice on the validation hold-out only.
- **CHOSEN: fedprism_s2**, pooled val 0.4704 (mean over main and budget_3_6_12, seeds 0-2, last 10 rounds).
- fedprism_kalman_v1 had the highest pooled val, 0.4718, but collapsed twice (single predicted class: main seed 0
  round 3, budget_3_6_12 seed 1 round 4) and is excluded by the no-collapse rule.
- Test accuracy, reported after the choice (mean of the last 10 rounds, n = 3 seeds):

| setting | kalman_v1 | S2 | nokalman | nokalman_step055 | S1 |
|---|---|---|---|---|---|
| main | 0.540 | 0.537 +- 0.021 | 0.515 | 0.424 | 0.212 |
| budget_3_6_12 | 0.404 | 0.402 +- 0.017 | 0.402 | 0.370 | 0.146 |

- Device model per (setting, seed) group: main s0 NVIDIA L40 (aoraki18), s1 RTX PRO 6000, s2 L40S; budget_3_6_12
  s0 L40S, s1 and s2 RTX PRO 6000. All arms of a group on one model (main s0 step055 re-run on aoraki18).
- S2 and kalman_v1 differ by 0.003 (main) and 0.002 (budget) in test accuracy; no claim is made that S2 is more
  accurate than v1. What S2 adds over v1 in these runs is the absence of collapses.

### Correction of the earlier interpretation (CP-10d findings, written before these runs)
1. **Not a step-size artefact.** The step-matched control (no Kalman, server_step 0.55) is much worse than the
   Kalman arms (main 0.424 vs 0.540 / 0.537; budget 0.370 vs 0.404 / 0.402) and worse than no-Kalman. The temporal
   stage's gain is therefore not explained by the smaller effective step; the earlier statement "its benefit may be
   explained by the effective step size alone" is refuted.
2. **The temporal premise was misread.** The earlier text said "consecutive updates are almost orthogonal, so the
   random-walk premise does not hold". That reading was wrong. If each round's aggregate is A_t = mu + e_t with
   noise much larger than the signal (||e_t|| >> ||mu||), then cos(A_t, A_t-1) is about ||mu||^2 / (||mu||^2 +
   sigma^2): small but positive, which is what was measured (median 0.01 to 0.07). Near-orthogonal consecutive
   updates are what noise-dominated estimates look like, and averaging over rounds is exactly what helps then.
3. **S1 failure supports low single-round SNR.** S1 shrinks each round towards 0 by max(0, 1 - v/||A||^2) using only
   that round; with a low per-round signal-to-noise ratio the factor is small and training slows (prediction P3
   came true): main 0.212, budget 0.146. S2 keeps temporal averaging where the correlation is detectable and
   avoided v1's collapses in these 6 groups.
4. **The old budget result did not reproduce.** CP-10b's budget_3_6_12 FedPRISM - Fed-HeLLo = -0.170 (seed 0,
   0.2573) came from one pre-0007c seed. Over 3 seeds the Kalman arms reach 0.404 (v1) and 0.402 (S2), equal to
   no-Kalman (0.402). The Fed-HeLLo comparison in budget_3_6_12 waits for the paired baseline re-runs.
5. Prediction P2 (S2 gate open in < 10% of layer-rounds): S2 scored 0.537 where S1 alone scored 0.212, so the gate
   cannot have been closed in most layer-rounds; P2 is very likely refuted. The measured fractions are produced by
   `python scripts/analysis/s2_stats.py log/` (gate open per setting, rounds 1-20 vs 21+, Kalman gain K
   mean / median / 10th / 90th percentile, S1 factor) and are to be pasted here; no number is filled in before then.

### Spec revision (0010): FedPRISM := S2
- `cp10_fedprism.yaml` in main, budget_3_6_12, k5, r500 and the sweep settings is now S2 (prism_kalman true,
  prism_stage2 s2). The previous content is kept as `cp10_fedprism_kalman_v1.yaml`.
- Ablations kept: fedprism_kalman_v1, fedprism_nokalman, fedprism_nokalman_step055, fedprism_s1.
- No log is renamed. The analysis names a run by its own flags (`cp10_runs.canonical_arm`): runs of
  cp10_fedprism.yaml made before 0010 count as fedprism_kalman_v1, runs made after it as fedprism_s2.
  `compare_cp10.py` and `select_cp10.py` use these names; FedPRISM in tables = fedprism_s2.

### Significance bar (pre-registered 2026-12-13, before any paired baseline re-run result exists)
Implemented in `scripts/analysis/significance.py` (also printed at the end of `compare_cp10.py`); unit-tested on
synthetic data with known answers (`tests/test_significance.py`).

**1. Seeds, fixed in advance.** main, budget_3_6_12 and k5: seeds 0-4 (5 seeds). r500: seeds 0-2 (cost). No
optional stopping: seeds are never added after seeing results to reach significance. A change of plan is written
here, with its reason, before the runs it affects.

**2. Primary claim, per setting: FedPRISM (S2) vs Fed-HeLLo.** Paired by (setting, seed); a pair enters only if both
runs are complete, made with the 0007c flags, and ran on the same device model (one model per group). Endpoint:
test accuracy, mean of the last 10 rounds. SIGNIFICANT only if ALL hold:
- a) mean paired margin >= 1.0 point (0.010);
- b) one-sided paired t-test p < 0.05 after Holm correction across the primary settings (main, budget_3_6_12, k5,
  r500);
- c) the bootstrap 95% CI of the mean paired margin (percentile, 10,000 resamples, fixed generator seed 0) has a
  lower bound > 0.
The one-sided Wilcoxon signed-rank p is reported with every test. Note: with 5 pairs its smallest possible value is
1/32 = 0.031 (with 3 pairs, 0.125), so it is a check of direction, not a gate. Every setting is reported, including
those where the claim is not significant.

**3. Secondary claims, each labelled as secondary,** with the same margin, t-test (Holm across the four settings
within the claim) and CI rules:
- (i) pooled across settings: paired test over all (setting, seed) pairs (verdict); a DerSimonian-Laird
  random-effects estimate over settings is reported for information;
- (ii) FedPRISM vs fedprism_nokalman (value of the temporal stage);
- (iii) FedPRISM vs FedAvgM m05 and vs m09;
- (iv) FedPRISM vs FedHera and Fed-PLoRA, when those runs exist.

**4. Power.** `python scripts/analysis/significance.py log/ --power-only` computes, per setting and comparison,
the SD of the MEASURED paired differences and the smallest margin detectable with 80% power by the one-sided paired
t-test at 5 seeds (at alpha 0.05 and at the Holm first-step alpha 0.0125), and the number of seeds that would make
that margin <= 0.010. Available now: S2 vs its ablations from the CP-10d groups (seeds 0-2); S2 vs Fed-HeLLo after
the baseline re-runs. The table is pasted here when it exists. Whether a setting needs more than its fixed seeds is
decided ONCE, from this table, before that setting's runs, and written here; never after its results.
(For orientation only, not a measurement: at 5 seeds the detectable margin is about 1.36 x the SD of the paired
differences at alpha 0.05 and 2.05 x at alpha 0.0125, from the noncentral t distribution.)

**5. Choices.** Validation is still the only basis for any method choice; test is reported only. No hyperparameter
change may be made to clear the bar. A setting that fails is reported as failing.

**6. Budget weak spot.** budget_3_6_12 is a weak spot for FedPRISM if the mean paired difference S2 - Fed-HeLLo over
its seeds is below 0, or if its primary verdict is NOT SIGNIFICANT while main's is SIGNIFICANT. Allowed follow-up:
diagnosis from the existing logs only. Any change to the method must apply to all settings, be chosen on
validation with the selection protocol, and be re-run in all settings; no budget-specific setting or flag.

**What the n supports.** At 5 seeds the per-setting t-test has 4 degrees of freedom; only margins that are large
relative to the seed-to-seed spread of the paired differences pass. NOT SIGNIFICANT means the data do not support
the claim at this n; it is not reported as evidence of no effect.

### Baselines and next settings (0010)
- Baseline re-runs (most urgent): fedhello, fedhello_fedavgm_m05, fedhello_fedavgm_m09 in the 6 selection groups
  (main and budget_3_6_12, seeds 0-2), each on its group's device model, 2 arms per job; the existing post-0007c
  fedprism_* runs are reused. Seeds 3 and 4 (fixed above) are new groups with fedprism_s2, fedprism_nokalman,
  fedhello, fedavgm m05 and m09; device models main s3 RTX6000, s4 L40S, budget_3_6_12 s3 RTX6000, s4 L40S
  (5 of the 10 main/budget groups on RTX PRO 6000). The other ablations (kalman_v1, step055, S1) stay at seeds 0-2:
  they served the selection and are not part of the claims above.
- Then k5 (seeds 0-4) and r500 (seeds 0-2), arms fedprism (S2), fedprism_nokalman, fedhello, fedavgm m05 / m09, each
  group on one model, about half on RTX PRO 6000. Planned after the baselines are in.

## CP-10d FINAL, 5 seeds (2026-12-13) and patch 0011
Source: Yasmeen's results log of 2026-12-13 (output of `compare_cp10.py` / `significance.py` in her repo root).
All numbers below are as reported there; none was computed in this patch.

### Primary claim (FedPRISM := S2), seeds 0-4, pre-registered bar (margin >= 1.0 point, p_holm < 0.05, CI > 0)

| comparison | main (n = 5) | budget_3_6_12 (n = 5) |
|---|---|---|
| S2 - Fed-HeLLo | +4.84 +- 2.97 points, p_holm 0.022, Wilcoxon 0.031, CI [+2.95, +7.48]: **SIGNIFICANT** | -5.42 +- 16.3, CI [-19.5, +4.8]: NOT SIGNIFICANT |
| S2 - fedprism_nokalman (secondary ii) | +2.13 +- 0.92, p_holm 0.006: SIGNIFICANT | -5.52 +- 12.7: NOT SIGNIFICANT |
| S2 - FedAvgM m05 (secondary iii) | +3.40 +- 1.56, p_holm 0.008: SIGNIFICANT | -6.62 +- 12.5: NOT SIGNIFICANT |
| S2 - FedAvgM m09 (secondary iii) | +13.1 (n = 4): NOT SIGNIFICANT | +11.5: NOT SIGNIFICANT |

- Absolute test accuracy, main (last-10 mean, n = 5): S2 0.539 +- 0.034, no-Kalman 0.520, Fed-HeLLo 0.490, m05 0.504.
- **Holm caveat.** The main p_holm above was computed with the 2 settings that have results so far. The bar
  pre-registers Holm across 4 settings (main, budget_3_6_12, k5, r500); with 4, main's p_holm may rise to about
  0.044 (her estimate). The verdict that counts is the one after k5 and r500 are in; it is not reported as final
  before then.
- Device model per group: main s0 L40, s1 and s3 RTX PRO 6000, s2 and s4 L40S; budget_3_6_12 s0 and s4 L40S,
  s1-s3 RTX PRO 6000.
- **Budget weak spot triggered** (rule 6: mean paired difference below 0, and NOT SIGNIFICANT while main is
  SIGNIFICANT). Reported: S2 is unstable in budget_3_6_12; in seed 4 it ends about 28 points below no-Kalman of the
  same job; the S2 gate is open in 80% of layer-rounds in budget vs 92% in main. Allowed follow-up: diagnosis from
  existing logs only (below).

### Budget diagnosis (pre-registered 2026-12-13, before `diagnose_budget.py` is run on the real logs)
`python scripts/analysis/diagnose_budget.py log/ --setting budget_3_6_12 --seeds 3 4 --reference-setting main`
reads eval.jsonl, rounds.jsonl and layers.jsonl of the existing runs. Questions, fixed now:
- D1 gate flapping: switches open <-> closed per layer; ||applied|| / ||A|| on the round after a switch vs others.
  Hypothesis: when the gate reopens, the Kalman state (built while S1 was applied) releases a large step.
- D2 S1 over-shrinkage: S1 factor on closed-gate layer-rounds, and the fraction where it is 0.
- D3 few contributors: fraction of layer-rounds with C < 2 (budget allocations give the deep layers few clients;
  then there is no same-round variance and the gate sees fewer cosines).
- D4 instability: train loss, val accuracy, distinct predicted classes and max logit norm in a window around the
  first round where S2 val is more than 5 points below the best other arm of the group for 5 evaluated rounds
  (descriptive threshold, not a test).
- D5 group effect: whether the other arms of the same job drop in the same rounds (a shared-run effect rather than
  an S2 effect).
The same numbers are printed for main (reference). The output is pasted here as reported. Rules: no fix is chosen
from this diagnosis on test; any change to the method must apply to all settings, be chosen on validation with the
selection protocol, and be re-run in ALL settings; no budget-only flag. Until then budget_3_6_12 is reported as
NOT SIGNIFICANT, with the negative mean.

### k5 (seeds 0-4) and r500 (seeds 0-2)
- Arms: fedprism (S2 config), fedprism_nokalman, fedhello, fedhello_fedavgm_m05, fedhello_fedavgm_m09. Same 0007c
  flags and hold-out as main (both settings inherit main's setting.yaml).
- One device model per group, alternating RTX PRO 6000 / L40S in planner order: k5 s0 RTX6000, s1 L40S, s2 RTX6000,
  s3 L40S, s4 RTX6000; r500 s0 L40S, s1 RTX6000, s2 L40S. Packed 2 + 2 + 1 (3 jobs per group). TIME from the
  planner's measured packed times (r500 runs 500 rounds, about 5x main).
- Power: the table from `significance.py log/ --power-only` (main and budget_3_6_12, now 5 seeds) is pasted here
  before the k5 jobs are submitted; the seed counts above stay fixed unless a change is written here first, with
  its reason, from that table only.

### Reproduction audit: why our Fed-HeLLo is about 6 points below the paper
Target (Fed-HeLLo paper, TNNLS 2025, Table II; CIFAR-100, ViT-base, 100 clients, 10 per round, 500 rounds,
1 local epoch, rank 16; as transcribed in Yasmeen's log):

| RoC | IID | 20/1.0 | 10/1.0 | avg |
|---|---|---|---|---|
| 6:3:1 | 86.50 | 82.57 | 78.49 | 82.52 |
| 1:1:1 | 87.11 | 84.64 | 79.76 | 83.84 |

FedRA at 6:3:1: 86.19 / 81.08 / 74.77 / 80.68. Our r500 seed 0 (pre-0010 code): Fed-HeLLo 72.59, FedPRISM v1 75.27,
i.e. about 5.9 points below 78.49.

Protocol differences found in the code (each is a candidate; none is measured yet):
1. **Metric.** The original `main.py` reports `best_result` = best_test_acc, the maximum test accuracy over all
   rounds (test evaluated every round). Our endpoint is the mean of the last 10 evaluated rounds, with sparse
   evaluation. A max over 500 noisy evaluations is biased upward relative to a last-10 mean. Our endpoint stays
   the pre-registered one; for comparison with the paper both are reported.
2. **Hold-out.** Our runs take 5,000 training images as a validation hold-out: 45k training images, and the
   class-wise partition is drawn on a different set.
3. **Freeze fix.** `fix_freeze_match true` changes which parameters Fed-HeLLo trains; the original code has the
   substring-match freeze behaviour.
4. **Private schedule** (prism_schedule private) vs the original global schedule.
5. **Sparse evaluation and RNG isolation** (0007c) change the random stream relative to the original.
6. Partition: the paper's "10/1.0" matches the original config pat_10 with dir_par_beta 1 (ClassWisePartitioner,
   RandomState(2)); no difference found.
To confirm from the paper text (not from memory): which Table II row and allocation variant gives 78.49, and that
the reported score is the best accuracy over rounds.

Audit ladder, setting `repro_audit` (the paper's own config, round 500, RoC 6:3:1 = heterogeneous_group
[6/10, 3/10, 1/10]), seed 0, all on one device model (L40S), each step adding one of our changes:
- A `paper_a_original`: original Fed-HeLLo method (ffm_fedavg_depthffm_fim), unchanged;
- B `paper_b_engine`: our engine on its equivalence path (Fed-HeLLo allocation, eq3, no Kalman, global schedule,
  fixes off, no hold-out, test every round, no RNG isolation);
- C `paper_c_private`: B + private schedule;
- D `paper_d_freezefix`: C + fix_freeze_match;
- E `paper_e_holdout`: D + 5,000-image hold-out, RNG isolation and eval stats.
`python scripts/analysis/repro_audit.py log/` reports best, last-10, final accuracy and the number of evaluations
for each; `--settings r500 repro_audit` adds the existing r500 runs (best vs last-10 can be read off right away).
A is the reproduction check: only if A is near 78.49 by the paper's metric is the code reproduction confirmed. The
paper-protocol claim (500 rounds, IID / 20/1.0 / 10/1.0 at RoC 6:3:1 and 1:1:1) requires the CI lower bound to
exceed the published value + 1.0 and is planned after the audit.

### GPU pinning by node feature (0011)
Per Yasmeen's inventory, partition aoraki_gpu_L40 holds NVIDIA L40 (aoraki18/19, feature l40) and L40S
(aoraki31-33, feature l40s). `aoraki_gpu_nodes.conf` now pins L40 with `--constraint=l40` and L40S with
`--constraint=l40s` instead of node lists; RTX6000 is not pinned. The in-job model check (exit 5 on mismatch) stays.

## Budget diagnosis result, S2b pre-registration and reproduction finding (2026-12-13, patch 0012)
Source: Yasmeen's message of 2026-12-13 and the files `diag_budget.txt`, `repro_r500.txt` and `power_table.txt`
in her repo root (outputs of `diagnose_budget.py`, `repro_audit.py --settings r500` and
`significance.py --power-only`). Numbers are as reported there.

### Diagnosis verdict (D1-D5, budget_3_6_12 seeds 3 and 4, reference main)
- **D2 is the mechanism.** With the gate closed, S2 falls back to S1 shrinkage, and S1 is the arm that failed
  selection (test 0.212 main). Budget closes the gate far more often: open fraction 0.59-0.63 in the early rounds vs
  0.87 in the reference; in seed 4 the S1 factor is 0 (update discarded) in 0.25 of the window's layer-rounds.
- D4: seed 4 collapsed to 1 predicted class in rounds 0-19 and never recovered (val 0.10).
- D5: fedprism_nokalman and Fed-HeLLo of the same job dipped (3 and 7 predicted classes) but recovered, so the
  early dip is shared; the failure to recover is specific to S2.
- D1 gate flapping is minor: ||applied|| / ||A|| 0.30 vs 0.375 on the round after a switch.
- D3: layer-rounds with C < 2 are 3.8-4.6% in budget vs 0.2% in main.

### S2b (pre-registered 2026-12-13, before any S2b run)
- **Definition.** Identical to S2 when the gate is open (Kalman output applied). When the gate is closed, the plain
  HT/Hajek estimate A is applied: the no-Kalman update, with no S1 shrinkage. The Kalman filter keeps running in
  both cases, as in S2. No new constants (gate window 20, n >= 5, alpha 0.05, as S2).
  Flag: `prism_stage2: s2b` (needs prism_kalman true); configs `cp10_fedprism_s2b.yaml` in main and budget_3_6_12.
  The S1 factor is still computed and logged as a diagnostic; it does not touch the update.
- **Rationale.** S1 is already shown to fail; S2b reduces exactly to no-Kalman wherever temporal averaging is not
  supported by the gate. Verified on CPU: with the gate closed the tiny engine run equals fedprism_nokalman bit for
  bit; with it open, S2b equals S2 (`tests/test_cp10d_stage2.py`).
- **Selection (validation only).** Candidates S2 and S2b; settings main and budget_3_6_12; seeds 0-4. The existing
  S2 runs are reused; each new S2b run goes on its group's device model (main s0 L40, s1 and s3 RTX6000, s2 and s4
  L40S; budget_3_6_12 s0 and s4 L40S, s1-s3 RTX6000). Score: pooled mean over the 10 runs of the mean val accuracy
  of the last 10 rounds. Eligible: no collapse (as before). Highest score wins; a difference below 0.001 is a tie,
  and a tie goes to S2b (simpler fallback). `python scripts/analysis/select_cp10.py log/ --protocol s2b`.
- **Consequence.** The winner becomes FedPRISM in every setting (main, budget_3_6_12, k5, r500), and the primary
  significance tests are run on it. If S2b wins, the main and budget_3_6_12 primary results above are re-reported
  with S2b (the S2b runs already exist by then; no other run is repeated). The FedPRISM arms of k5 and r500 wait
  for the choice; their other arms (no-Kalman, Fed-HeLLo, m05, m09) do not depend on it.
- This selection uses the 5 seeds whose test results are already known for S2. The choice itself uses only
  validation, but it is not blind to the budget weak spot, which motivated S2b; it is reported as such.

### Power (significance.py --power-only, main and budget_3_6_12 at 5 seeds)
The table in `power_table.txt` is to be pasted here verbatim. It was not available to this patch, and no number is
filled in from memory. The decision on k5 seeds (fixed at 5 unless this table says otherwise) is written here
together with the table, before the k5 jobs.

### Reproduction finding (r500 seed 0)
- The metric explains about 2.8 of the 5.9-point gap: Fed-HeLLo best-over-rounds 75.34 vs last-10 72.59 (paper
  78.49). FedPRISM v1 best 77.84; no-Kalman best 77.64.
- The remaining ~3.2 points are to be explained by the audit ladder A-E (running: jobs 6825536-6825538).
- **Reporting rule from now on:** both metrics are reported everywhere (compare_cp10.py prints the best-over-rounds
  test accuracy, and the paired difference in it, next to the last-10 mean). Every claim stays on the
  pre-registered last-10 mean. With sparse evaluation the best is over evaluated rounds only.

## k5 instability and the S2c candidate (2026-12-14, patch 0013; pre-registered before the diagnosis is run)
Source: Yasmeen's results log of 2026-12-14. k5, seeds 0-4: fedprism_nokalman seed 1 collapsed (-17.6 points vs
Fed-HeLLo; mean -1.5 +- 9.3). The instability is therefore not only in the Kalman stage, and S2b's closed-gate
fallback is exactly this estimator. Reproduction results moved to docs/REPRODUCTION.md.

### Diagnosis (before any S2 / S2b / S2c selection)
`python scripts/analysis/diagnose_budget.py log/ --setting k5 --seeds 1 --arm fedprism_nokalman --weights`
prints, for k5 seed 1 no-Kalman against every other arm of its group: when it falls behind, train loss, val,
distinct predicted classes and logit norm around it (D4/D5), and D6: per layer-round C, lambda* (and how often its
relative guard fires), the Kish ESS of the final, Hajek and Eq. 3 weights, the largest weight, sigma fallbacks,
zero-delta contributors and ||A|| / the layer's median ||A||; before / in / after the window, in rounds 0-19, per
layer in the window, and the same for the other k5 seeds of no-Kalman (reference). Runs before this patch do not log
the weights; for them D6 recomputes them from the logs (pi from the previous round's s_j by water-filling, the
contributors, the weights, the logged lambda). The recomputation was checked against the logged values on the CPU
engine (`test_engine_weight_logging_matches_offline_recomputation`). From this patch on every PRISM run logs
w_max, ess_f, ess_h, ess_3, lam_guard and ess_guard in layers.jsonl (logging only).

**Hypothesis H (pre-registered).** The HT/Hajek blend with very few contributors gives high-variance updates early:
the collapse of k5 seed 1 no-Kalman starts in layer-rounds whose blend weights have fewer than 2 effective
contributors.
**H counts as supported only if all three hold** (descriptive, from the D6 output; no test, no threshold tuned):
- (a) in the window, the fraction of layer-rounds with ESS_f < 2 is higher than the mean of the same fraction in
  the reference seeds over the same rounds;
- (b) in the window, the median ESS_f on the top-10% ||A|| / median layer-rounds is lower than on the rest;
- (c) most (> 50%) of the ESS_f < 2 layer-rounds in the window have C >= 2 (only there can a weighting rule act;
  with C = 1 every estimator applies the single delta).
The output is pasted here as reported, with the verdict, before any selection run is submitted.

### S2c (defined now, before the diagnosis; used only if H is supported)
- Definition: S2b plus one rule in the adaptive blend: a layer-round with C >= 2 whose Hajek weights have Kish ESS
  < 2 uses the Eq. 3 average (lambda = 0) instead of lambda*. Everything else is S2b. Flag `prism_ess_guard: true`
  (needs prism_stage2 s2b and prism_agg adaptive); configs `cp10_fedprism_s2c.yaml` in main, budget_3_6_12 and k5.
- Why this rule: Var(sum w_i x_i) = sigma^2 sum w_i^2 = sigma^2 / ESS, so a weighting with ESS < 2 has more variance
  than the average of two equal-weight contributions. The threshold 2 is the minimum the method already requires for
  any same-round statistic (C >= 2), applied to the effective rather than the raw count. It is not tuned, and no
  other value is tried. Eq. 3 is the fallback because it is Fed-HeLLo's own estimator, with the largest ESS for
  uniform weights.
- Limits, stated in advance: the rule cannot act on C = 1 layer-rounds, and it changes the input of the Kalman
  stage, so it also changes S2c's gate-open rounds relative to S2b.
- Verified on CPU: the guard fires exactly when ESS_h < 2 and then lambda = 0; otherwise S2c = S2b
  (`tests/test_cp10d_stage2.py`).

### Selection: S2 vs S2b vs S2c in ONE run (pre-registered; supersedes the 0012 S2 vs S2b protocol)
- Candidates: fedprism_s2, fedprism_s2b, fedprism_s2c (S2c only if H is supported; otherwise S2 vs S2b,
  `--protocol s2b_k5`). Settings: main, budget_3_6_12, k5. Seeds 0-4. Validation only.
- Score: pooled mean over the 15 runs of each candidate of the mean val accuracy of the last 10 rounds. Eligible: no
  collapse (no evaluated round > 2 with a single predicted class). Highest eligible score wins; differences < 0.001
  are ties, resolved in the order S2b, S2c, S2 (simplest fallback first).
  `python scripts/analysis/select_cp10.py log/ --protocol s2c` (or `--protocol s2b_k5`).
- Runs needed: every (candidate, setting, seed) without a complete 0007c run: S2 in k5 (all 5 seeds; the k5
  FedPRISM arm was held back), S2b in main / budget_3_6_12 (if not yet run under the 0012 plan) and k5, S2c in all
  three. Each run on its group's device model (k5: s0 RTX6000, s1 L40S, s2 RTX6000, s3 L40S, s4 RTX6000).
- The winner becomes FedPRISM in every setting (cp10_fedprism.yaml), and the primary significance tests use it.
  Caveat, stated in advance: S2b and S2c were proposed after seeing test results in budget_3_6_12 and k5; the choice
  uses only validation, but it is not blind, and it is reported as such.

## H verdict, selection S2 vs S2b, exploratory collapse analysis (2026-12-14, patch 0014)
Source: Yasmeen's message of 2026-12-14 and `diag_k5.txt` in her repo root (output of `diagnose_budget.py --setting k5
--seeds 1 --arm fedprism_nokalman --weights`). Numbers as reported there.

### H: NOT SUPPORTED
The collapsed run (k5 seed 1, no-Kalman) has the same blend-weight statistics as the non-collapsed seeds of the same
arm: fraction of layer-rounds with ESS < 2 0.17 vs 0.17-0.24; C <= 2 0.24 vs 0.26-0.31; largest weight 1.00 in all;
mean lambda* 0.29 vs 0.17-0.38. Condition (a) fails, so H is not supported. Per the pre-registration:
- **S2c stays OUT of the selection.** Its code and configs remain (flag off by default) but are not used for any
  claim or choice.
- **The selection is `--protocol s2b_k5`:** S2 vs S2b, settings main, budget_3_6_12 and k5, seeds 0-4, validation
  only, no-collapse rule, a tie (< 0.001) goes to S2b. Everything else as written in the S2c section above.

### Exploratory (NOT confirmatory): early collapse across arms
Labelled exploratory: not pre-registered, from existing logs only, nothing is chosen from it, and no change is
proposed from it until Yasmeen has reviewed it.
Observation that motivated it (Yasmeen; corrected below: Fed-HeLLo does collapse early too): the failures share an early single-class collapse (min distinct predicted
classes 1-3 in rounds 1-20) and slow recovery: k5 s1 no-Kalman, budget s4 S2, kalman_v1 main s0 and budget s1,
FedAvgM m09; Fed-HeLLo never below 8 classes.
`python scripts/analysis/explore_collapse.py log/ --settings main budget_3_6_12 k5 r500` prints, per setting and arm
(complete runs with the 0007c flags only):
- E1 how many runs have min distinct predicted classes <= 3 in rounds 1-20 (0-based, inclusive; val_stats), and the
  paired final difference vs Fed-HeLLo (test, last-10 mean) for collapsed and non-collapsed runs separately;
- E2 in rounds 1-20, the fraction of layer-rounds whose blend has one dominant client (largest weight > 0.9), the
  fraction with C = 1, and dominant with C >= 2; Fed-HeLLo and FedAvgM use Eq. 3 (equal weights), recomputed from
  the contributors, so they are the reference;
- E3 whether the global head ever moved (head_change_norm; bug 4.8: the head is never aggregated, so 0 is expected
  in every arm), and mean val logit norm and predictive entropy in rounds 1-20 and in the last 10 rounds, collapsed
  vs non-collapsed. The logs have no predicted-class histogram, so class-prior drift is seen only through distinct
  classes, entropy and logit norm.
The output is pasted here as reported, marked exploratory.

### Commands for the S2 vs S2b selection
`python scripts/analysis/plan_cp10_hours.py --groups main:0,1,2,3,4 budget_3_6_12:0,1,2,3,4 k5:0,1,2,3,4
--arms fedprism:fedprism_s2b --only-missing --pack --measured log/` lists the missing runs and prints one
`submit_cp10.sh` line per group, on the group's existing device model (max 2 arms per job). `fedprism` is the S2
config (counted as fedprism_s2), so in main and budget_3_6_12 only S2b is missing, and in k5 both S2 and S2b.

## Head regime: aggregate_head = true for all arms (plan, pre-registered 2026-12-14, patch 0015; nothing run)
**Status (2026-12-14): DEFERRED** by Yasmeen's E3 judgment below ("E3 judgment and head regime"); no submission is
prepared. The plan stays unchanged for a possible later robustness check of all methods, after the S2 / S2b selection
is final.
**Trigger.** These runs are made only if Yasmeen judges, from the exploratory E3 output (head_change_norm, logit
norm and entropy of collapsed vs non-collapsed runs), that the frozen random head (bug 4.8) is implicated in the
early collapses. That judgment is written here, with the E3 lines it rests on, before any run below is submitted.
If E3 does not implicate the head, the plan is not run and that is recorded too.

**Regime.** aggregate_head true (0008 section 4): every arm uploads its head delta and the server applies a
sample-weighted FedAvg of the head deltas after the LoRA aggregation (server_step / FedAvgM act on LoRA only). The
same rule for every arm; nothing else changes. Settings `main_headagg`, `budget_3_6_12_headagg`, `k5_headagg`; each
arm file is the frozen-regime arm file plus `aggregate_head: true` (checked: that is the only difference).

**Arms.** fedhello, fedhello_fedavgm_m05, fedhello_fedavgm_m09, fedprism (= the variant chosen by the S2 vs S2b
selection; cp10_fedprism.yaml is updated to it before these runs), fedprism_nokalman. (fedprism_s2b has a config in
case it is needed as a secondary arm; it is not in the plan.) Seeds 0-4. 3 settings x 5 seeds x 5 arms = 75 runs.

**Pairing.** Each (setting_headagg, seed) group runs on the device model of the frozen-regime group (setting, seed),
so every regime difference is paired by seed and device model. Max 2 arms per job (3 jobs per group).
`python scripts/analysis/plan_cp10_hours.py --groups main_headagg:0,1,2,3,4 budget_3_6_12_headagg:0,1,2,3,4
k5_headagg:0,1,2,3,4 --arms fedhello:fedhello_fedavgm_m05:fedhello_fedavgm_m09:fedprism:fedprism_nokalman
--only-missing --pack --measured log/ --model-of-base _headagg` prints one submit line per job with the base
group's model and measured TIME.

**Questions and rules** (`python scripts/analysis/compare_regimes.py log/`):
- R1 (per arm and setting): headagg - frozen, test accuracy last-10 mean, paired by seed: mean, bootstrap 95% CI,
  two-sided paired t, Holm across the 3 settings within the arm. Direction not assumed; no margin. Described as
  "regime effect" only where the Holm-adjusted p < 0.05 and the CI excludes 0.
- R2 (per arm and regime): early-collapse count (min distinct predicted classes <= 3 in rounds 1-20). The head
  hypothesis predicts fewer collapses under headagg for the arms that collapsed; reported as counts, no test (n = 5).
- R3 (inside headagg): the primary bar (FedPRISM vs Fed-HeLLo: margin >= 1 point, one-sided paired t, Holm across
  the 3 headagg settings, bootstrap CI > 0) as its own family. It does not replace the frozen-regime primary claim;
  both are reported, and the regimes are never pooled.
- Validation only for any choice; no choice is planned from these runs. Test is reported.

## FedPRISM-D (implemented, patch 0016; pre-registered 2026-12-14 before any run)
Spec (Yasmeen, 2026-12-14): Mime-Lite-style local step using the server's per-layer estimated update from the selected
S2 / S2b variant, download only; beta chosen on validation; ablation SCAFFOLD with HT-weighted server control.

**Definition** (`prism_d_mode: mime`, `prism_d_beta`; utils/prism_d.py). After round t-1 the server keeps, per LoRA
layer l, Delta_l = the LoRA update it actually applied (estimator output after server_step / FedAvgM), and sends
u_l = Delta_l / ||Delta_l|| to each client of round t for the layers it trains (download only; +1 LoRA-sized vector
per trained layer, logged as bytes_down_extra). In every local step the gradient of each trained layer (its LoRA
tensors concatenated) is replaced by d_l = (1 - beta) g_l - beta ||g_l|| u_l: the server direction, as a descent
direction, scaled to the current gradient's norm. The norm matching is a design choice made here: it is
scale-free (unchanged under fp16 loss scaling) and needs no conversion between update units and gradient units
(AdamW steps are not gradients). beta = 0, round 0 and layers without a stored update are the plain client
(checked bit for bit on CPU: `tests/test_cp10d_prism_d.py`).
**Known risk, stated before any run.** The CP-10d diagnosis found consecutive aggregated updates nearly orthogonal
(median cos(z_t, z_t-1) 0.01-0.07). The previous round's applied update is therefore only weakly aligned with the
current round's mean update; the correction may mostly add a stale direction. beta = 0 is in the grid, so "no
correction" can win the selection.
**SCAFFOLD ablation** (`prism_d_mode: scaffold`): option II controls per client and trained layer, server control
updated with Horvitz-Thompson weights 1/pi_il over the contributors, divided by N clients; control deltas count in
bytes_up. With AdamW the option II control is in Adam-step units, not gradient units (stated, not corrected); a
client's control is on average about 10 rounds old when used again with 10 of 100 clients per round.
No convergence guarantee is claimed for either.

**beta selection (validation only).** Grid beta in {0, 0.25, 0.5, 0.75, 0.9}; beta = 0 is the frozen FedPRISM arm
itself. Setting sweep_E5 (E = 5, drift on), seed 0. Score: val accuracy, mean of the last 10 rounds; no-collapse
rule; ties (< 0.001) go to the smaller beta. `python scripts/analysis/select_cp10.py log/ --protocol prism_d_beta`.
**Parameterised over the base.** Every FedPRISM-D and SCAFFOLD config exists on both bases in sweep_E1/E3/E5/E7:
`cp10_fedprism_d_b*.yaml` / `cp10_fedprism_scaffold.yaml` on S2 (cp10_fedprism.yaml) and
`cp10_fedprism_s2b_d_b*.yaml` / `cp10_fedprism_s2b_scaffold.yaml` on S2b (cp10_fedprism_s2b.yaml); each pair
differs only in prism_stage2 (checked). The base is the winner of `select_cp10.py --protocol s2b_k5`, and the
matching protocol is used: `--protocol prism_d_beta` (S2) or `--protocol prism_d_beta_s2b` (S2b). No file is edited
after the selection.

**Success (pre-registered; AMENDED before any run, see "FedPRISM-D amendment" below - the amended criterion is the
one that counts).** Arm = FedPRISM-D with the chosen beta; settings sweep_E1 and sweep_E5; seeds 1, 2, 3
(seed 0 chose beta); paired by seed with fedhello on the same device model; means over the seeds. SUCCESS only if,
at BOTH E = 1 and E = 5: C1 global_drift 1 - cos (mean over rounds) lower than fedhello; C2 mean rel_drift_trained
lower than fedhello; C3 no early single-class collapse (no evaluated round 1-20 with one predicted class) in any
seed; C4 val accuracy (last-10 mean) higher than fedhello. `python scripts/analysis/fedprism_d_check.py log/ --arm
fedprism_d_b<chosen>` prints C1-C4 and the verdict; test accuracy is printed after it. Secondary (no verdict): the same
table vs FedPRISM without -D, and SCAFFOLD vs fedhello. With 3 seeds this is a direction check, not a significance
test, and it is reported as such.
**Caveat on C1 / C2, stated before any run.** The drift oracle (0008 A) is the same client trained without any
correction (rank-64 LoRA on all layers). A correction that pulls a client towards the server direction moves it away
from its own uncorrected oracle, so rel_drift_trained can rise by construction even if the global update improves.
The criteria are kept as specified; this is how a C2 failure would have to be read.

**Runs (nothing submitted).** Configs `cp10_fedprism_d_b{025,05,075,09}.yaml` and `cp10_fedprism_scaffold.yaml` in
sweep_E1/E3/E5/E7. Step 1, beta: sweep_E5 seed 0, the four D arms on the chosen base, plus
the base itself (beta 0: fedprism for S2, fedprism_s2b for S2b). Step 2, check: sweep_E1 and sweep_E5, seeds 1-3,
arms fedhello, the base, its D arm with the chosen beta, its SCAFFOLD arm. Drift doubles local compute and keeps a second model in memory: run
`cp10_memcheck` on a sweep setting before packing, and use the planner with `--measured`; the planner flags missing
measurements for E > 1.

### Exploratory collapse analysis: output and readings (2026-12-14; EXPLORATORY, not confirmatory)
Source: `explore_collapse.txt` in Yasmeen's repo root (output of `explore_collapse.py`); readings are Yasmeen's and
are exploratory as well. Nothing is chosen from them.
1. **Early collapse (<= 3 predicted classes in rounds 1-20) is common to ALL arms, Fed-HeLLo included:** Fed-HeLLo
   budget_3_6_12 2/5, k5 1/5, main 2/5, r500 1/3. **Correction:** the earlier note in this file ("Fed-HeLLo never
   below 8 classes") is wrong. Collapse itself does not determine the outcome; non-recovery does (e.g. budget: FedAvgM
   m05 collapsed runs +2.1 vs Fed-HeLLo; fedprism_s2 seed 4 -33).
2. **E2 refutes "uneven PRISM weights cause it":** PRISM layer-rounds with largest weight > 0.9 are FEWER than with
   Eq. 3 (budget 0.04 vs 0.069; k5 0.067 vs 0.100), and all come from C = 1 rounds.
3. **E3:** the head never moved in any run (frozen random initialisation, bug 4.8). This is common to all arms, so it
   cannot explain differences between arms. The head-regime plan (0015) stays as a test of a shared fix of bug 4.8,
   pre-registered as a regime comparison, not as an explanation of the arm differences.
4. **Non-recovery coincides with small early effective steps:** collapsed runs' early val logit norm is about 1.2
   (FedAvgM m09), 1.3 (S1) and 1.39 (S2, budget) vs about 1.7-1.8 for no-Kalman, Fed-HeLLo and m05; the low-norm arms
   carry the large deficits. Consistent with D2 (S2's closed-gate S1 fallback) and in line with S2b, which removes
   that fallback. Not a confirmatory result; the S2 vs S2b selection (validation only) decides.
Status: the s2b_k5 selection runs were submitted by Yasmeen (15 jobs); the choice is made with
`select_cp10.py --protocol s2b_k5` once they finish.


## E3 judgment and head regime (2026-12-14, recorded before anything runs)
Yasmeen's judgment, verbatim: "E3 does NOT implicate the frozen head in the differences between arms: the head never
moved in any run of any arm, so it is a shared condition. The headagg regime is DEFERRED - not part of the current
claims; it may be run later as a robustness check for all methods, only after the S2/S2b selection is final, with its
plan unchanged." No submission is prepared for it.

## FedPRISM-D amendment (2026-12-14, patch 0017; before any FedPRISM-D run)
**Reason.** The drift oracle (0008 A) is the UNCORRECTED client. Any client-side correction moves the client away from
its own uncorrected oracle, so rel_drift_trained (and rel_drift_all) rise by construction; they cannot measure whether
the correction helps. global_drift compares the update the server applied with the full-participation, all-layer
oracle aggregate, which does not have this built-in bias towards the uncorrected client.
**Amended success criterion (replaces C1-C4 above).** FedPRISM-D with the chosen beta vs fedhello, at E = 1
(sweep_E1) AND E = 5 (sweep_E5), seeds 1-3, paired by seed on the same device model, means over the seeds:
- C1 lower global_drift (1 - cos, mean over rounds);
- C2 no single-class collapse in rounds 1-20 in any seed;
- C3 higher val accuracy (last-10 mean).
SUCCESS only if C1-C3 hold at both E. Test accuracy is reported after the verdict.
**Descriptive only, with the bias stated:** rel_drift_trained of every arm and FedHera's rel_drift_all; never pass/fail.
**Staleness measured:** every FedPRISM-D run logs cos(u_{t-1,l}, applied_{t,l}) per layer and its mean
(rounds.jsonl prism_d.cos_prev_dir / mean_cos_prev_dir): how well the direction the clients used matches the update
applied in the same round. `fedprism_d_check.py` prints its mean.
**Unchanged:** beta grid {0, 0.25, 0.5, 0.75, 0.9} at E = 5, seed 0, validation only, ties to the smaller beta
(beta = 0 lets the selection switch the correction off if the server direction is stale). Nothing runs until the
S2 / S2b selection is final.
**3-round smoke setting.** `prism_d_smoke`: each arm is its sweep_E5 arm with round 3 (and test in the last 3 rounds):
fedhello, fedprism, fedprism_s2b, fedprism_d_b05, fedprism_s2b_d_b05, fedprism_scaffold, fedprism_s2b_scaffold.
CPU check: `tests/test_prism_d_smoke.py` (config identity for all arms; 3 rounds of two arms through main.py on the
tiny offline setup). GPU smoke on Aoraki (not prepared as a submission; the command when wanted):
`GPU=L40S SETTING=prism_d_smoke SEED=0 PACK=1 TIME=01:00:00 ARMS=fedprism_d_b05:fedprism_s2b_d_b05:fedprism_scaffold:fedprism_s2b_scaffold scripts/sbatch/submit_cp10.sh`
(drift doubles memory: check with cp10_memcheck before packing).

## FedHera baseline (implemented, patch 0018; nothing run)
Engine `method: fedhera` (algorithms/engine/ffm_fedhera.py), ported from FedHera 13ea5c1 (Apache-2.0); equivalence
notes and the 15 flagged deviations in docs/FEDHERA_PORT.md. Arms in main/, budget_3_6_12/ and sweep_E1/3/5/7/:
`fedhera_m1` (primary, matched upload), `fedhera_m2` (their native tiers, secondary, about 4 x our upload, reported
with its bytes), `fedhera_prismagg_m1` (FedHera client side + PRISM per-module aggregation, S2) and
`fedhera_prismagg_s2b_m1` (same with S2b); only the variant matching the S2/S2b selection is used. Same fix flags,
schedule, hold-out and evaluation as every arm. Smoke setting `fedhera_smoke` (3 rounds). Nothing is submitted
before the S2/S2b selection is final; the FedHera comparison (Fed-HeLLo, chosen FedPRISM, FedHera M1,
FedHera+PRISM-agg M1; main and budget_3_6_12; seeds 0, 1, 2; val for any choice; M2 secondary) is pre-registered
in docs/FEDHERA_PLAN.md section 6 and uses the same significance bar as every comparison here.

## Drift sweep: fedhello, FedHera, FedPRISM, FedPRISM-D over E (pre-registered 2026-12-14, patch 0019; nothing run)
Extends section B (local-epoch sweep) with FedHera and FedPRISM-D; questions fixed now, before any sweep run.
**Order.** Nothing runs before the S2/S2b selection (`--protocol s2b_k5`) is final; then the FedPRISM-D beta step
(`--protocol prism_d_beta` or `prism_d_beta_s2b`, sweep_E5 seed 0); then this sweep.
**Arms** (configs already in sweep_E1/E3/E5/E7, drift on, same fix flags; `drift_sweep.py arms` prints them):
fedhello; FedHera = `fedhera_m1` (matched upload); FedPRISM = the selected base (`fedprism` counted as fedprism_s2,
or `fedprism_s2b`); FedPRISM-D = that base's D arm with the chosen beta. Secondary (`--with-prismagg`): FedHera +
PRISM aggregation on the same base. fedprism_nokalman and the `_lr2x` stress variants are not part of this sweep.
**Runs.** E in {1, 3, 5, 7}, seed 0, 100 rounds, one device model for all E (`--models`); runs already made in a
sweep setting with the same flags are reused (the beta step's sweep_E5 seed 0 runs). The FedPRISM-D success check
(C1-C3, E = 1 and 5, seeds 1-3, `fedprism_d_check.py`) is separate and unchanged.
**Metrics** (drift.jsonl, mean over rounds; val from eval.jsonl): global_drift 1 - cos and rel. error (applied
update vs the full-participation all-layer oracle aggregate), agg_err rel. error, mean_rel_drift_trained and
mean_rel_drift_all, mean dispersion, val last 10, early single-class collapse (rounds 1-20), and for FedPRISM-D the
staleness mean cos(u_t-1, applied_t).
**Questions (descriptive, seed 0, no significance and no effect size):**
Q1 does global_drift grow with E for each arm, and is each arm's global_drift below fedhello's at every E?
Q2 what share of the global error is aggregation error (agg_err rel / global rel) per arm and E?
Q3 does the order of the arms by val accuracy change with E?
Q4 does any arm collapse early (one predicted class in rounds 1-20) at any E?
**Bias, stated with every table.** rel_drift_* use the uncorrected client as the oracle, so client-side corrections
(FedPRISM-D) raise them by construction; FedHera trains every layer, so its rel_drift_trained equals
rel_drift_all and is not comparable with the partial-layer arms' rel_drift_trained. They are descriptive only.
**Cost.** The drift oracle trains every client twice and holds a second model copy: run `cp10_memcheck` on a sweep
setting (with fedhera_m1, which trains all 12 layers) before packing; without measured sweep times the planner
uses its flagged 03:00:00 default.
**Report.** `python scripts/analysis/drift_sweep.py report log/ --base <s2|s2b> --beta <025|05|075|09>`; plots with
`plot_drift.py log/ --settings sweep_E1 sweep_E3 sweep_E5 sweep_E7`.

## S2/S2b selection result and S2j, the last method change (2026-12-14, patch 0020; pre-registered before any S2j run)

### Selection result (`select_cp10.py --protocol s2b_k5`), recorded verbatim
"NO ELIGIBLE CANDIDATE under the pre-registered no-collapse rule (S2: 9 collapse rounds, budget s4 / k5 s3; S2b: 1,
k5 s1 round 3). Record this verbatim; do not relax the rule." The rule is not relaxed.

### Exploratory reading (EXPLORATORY, not confirmatory; read after the selection output)
- S2's closed-gate fallback (S1) shrinks toward ZERO, which stalls learning when a layer has few contributors
  (budget s4 val 0.10, k5 s3 val 0.19).
- S2b applies the raw noisy estimate: on main it is 3.2 points below S2 (mean val 0.513 vs 0.546).
- k5 s1 also fails for fedprism_nokalman (0.21), while fedhello reaches 0.38.

### S2j (definition, fixed now; this is the LAST method change)
- Gate open: as S2 / S2b (the temporal Kalman stage, the same t-gate on cos(z_t, z_t-1), same constants).
- Gate closed: positive-part James-Stein shrinkage of the layer's HT/Hajek blend estimate z = wf . D toward the SAME
  round's Eq. 3 average e3 = w3 . D (Fed-HeLLo's equal average of the uploaded updates of that layer; w3 = omega /
  sum omega, uniform under `weighting: uniform`):
  x = e3 + max(0, 1 - v / ||z - e3||^2) (z - e3),  v = sigma2 * sum_i (wf_i - w3_i)^2,
  where sigma2 is the per-client dispersion EMA that lambda_star already uses (per tier once observed, else pooled),
  so v is the variance (trace) of z - e3 = (wf - w3) . D under independent clients with that dispersion. No new
  constant. Code: `utils/prism.py: s2j_factor`, `PrismLayerState(stage2='s2j')`; flag `prism_stage2: s2j`; logged
  per layer: s2j_factor, s2j_var (layers.jsonl), mean_s2j_factor (rounds.jsonl).
- Nesting. Factor 1 gives z, the plain estimate (S2b's closed output). Factor 0 gives e3, Eq. 3 (Fed-HeLLo's
  average). When wf = w3 (lambda* = 0, one contributor, or equal inclusion probabilities), z = e3 and S2j applies
  Eq. 3 exactly. S1 is the same positive-part James-Stein form with target 0 (and the variance of z):
  S1 = 0 + max(0, 1 - v_z / ||z - 0||^2) (z - 0). S2j only changes the target, from 0 to e3, and the variance to the
  one of the shrunk component z - e3.
- Why it addresses both failure modes (a hypothesis, not a guarantee):
  (1) S2's stall: S1 sends a noisy layer update to zero; S2j's floor is e3, so a noise-dominated round still applies
  Fed-HeLLo's average instead of nothing.
  (2) S2b's noise: S2b applies z including its noisy reweighting component z - e3; S2j shrinks exactly that component,
  to zero when ||z - e3||^2 <= v (the reweighting is not distinguishable from noise).
  Limits, stated now: James-Stein dominance holds for Gaussian noise with known variance in dimension >= 3; here
  sigma2 is an EMA estimate and client deltas are not Gaussian. The open-gate (Kalman) rounds and the PRISM
  allocation are unchanged, so S2j cannot remove a collapse that comes from them; k5 s1 also fails without the
  Kalman stage (nokalman 0.21).
- Tests: tests/test_cp10d_s2j.py (formula, limits, nesting, open gate = S2, a closed gate that S1 sends to zero is
  not zero under S2j, tiny engine run).

### S2j decision (`select_cp10.py --protocol s2j`)
S2j alone on main, budget_3_6_12, k5, seeds 0-4, 100 rounds; the existing S2 and S2b runs of the same (setting,
seed) are reused for comparison only, and must be on the same device model (the planner keeps each group's model).
Score as before: mean val accuracy of the last 10 rounds, pooled over the 15 runs. ACCEPT S2j only if
(a) no collapse (no evaluated round > 2 with one predicted class, the unchanged rule) AND
(b) pooled val(S2j) >= max(pooled val(S2), pooled val(S2b)), no tie margin.
Otherwise FedPRISM := S2 for the paper (config `fedprism`, counted as fedprism_s2), and budget_3_6_12 and k5 are
reported as limitations. The decision is printed before any test accuracy. Missing / incomplete runs or a device
mix: no decision (exit 2).

### Confirmation on fresh seeds (after the decision; FedPRISM frozen)
Every final claim is run on seeds 5-9, which no selection used: settings main, budget_3_6_12, k5, r500; arms
fedhello, fedhello_fedavgm_m05, fedhello_fedavgm_m09, the frozen FedPRISM, fedhera_m1, fedhera_m2. The pre-registered
significance bar (margin >= 0.010, one-sided paired t with Holm across the four settings, bootstrap CI > 0; FedAvgM
and FedHera as secondary claims with the same rules) applies to these runs only:
`significance.py log/ --confirmation --fedprism <fedprism_s2j | fedprism_s2>`. Results on seeds 0-4 are reported as
development results. Open point, not decided here: the FedPRISM-D check (seeds 1-3) and the drift sweep (seed 0) are
development / descriptive; a FedPRISM-D claim in the paper would need its own fresh-seed confirmation.

### Commands (planner only; nothing submitted from here)
1. S2j runs (15; each group keeps the device model of its S2 / S2b runs):
   `python scripts/analysis/plan_cp10_hours.py --groups main:0,1,2,3,4 budget_3_6_12:0,1,2,3,4 k5:0,1,2,3,4 --arms fedprism_s2j --pack --measured log/`
2. Decision: `python scripts/analysis/select_cp10.py log/ --protocol s2j`
3. Confirmation, with F = fedprism_s2j if accepted, else fedprism (S2):
   `python scripts/analysis/plan_cp10_hours.py --groups main:5,6,7,8,9 budget_3_6_12:5,6,7,8,9 k5:5,6,7,8,9 r500:5,6,7,8,9 --arms fedhello:fedhello_fedavgm_m05:fedhello_fedavgm_m09:F:fedhera_m1:fedhera_m2 --pack --measured log/`
   FedHera has no measured time or memory yet: run `fedhera_smoke` and `cp10_memcheck` with fedhera_m1 before
   packing it with another arm; the planner flags unmeasured arms with its 03:00:00 default.

## S2j decision and FedPRISM frozen as S2 (2026-12-15, recorded before any confirmation run)
Recorded verbatim from select_s2j.txt (repo root on Aoraki), as given: "S2j decision: REJECTED by the pre-registered
rule (collapse k5/seed 1/round 3), although pooled val 0.4283 >= 0.4201. FedPRISM := fedprism_s2, FROZEN."
Test accuracies reported after the decision (not used for it), mean of the last 10 rounds, seeds 0-4:
main S2 0.5422, S2j 0.5096, S2b 0.5098; budget_3_6_12 S2 0.3422 +- 0.122, S2j 0.4142, S2b 0.3959; k5 S2 0.3627,
S2j 0.3565, S2b 0.3487.
- FedPRISM = fedprism_s2 = config `cp10_fedprism.yaml` (prism_stage2 s2), frozen. No further method changes.
- budget_3_6_12 and k5 are pre-registered limitations of S2 (its closed-gate collapses there, see above).
- S2b and S2j stay in the paper as ablations, on the development seeds 0-4 only.
- FedPRISM-D is an optional extension on the S2 base: its beta grid (seed 0, E = 5, validation) is development;
  any paper claim about it needs its own fresh-seed runs.

## Confirmation (pre-registered 2026-12-15, patch 0021; supersedes the 0020 confirmation paragraph; nothing run)
Starts only after the code validation (V1-V9, docs/VALIDATION.md) passes. FedPRISM = fedprism_s2, frozen.
**Settings** `confirm_main`, `confirm_budget_3_6_12`, `confirm_k5`, `confirm_r500`: the CP-10 settings main,
budget_3_6_12, k5, r500 with NO validation hold-out (`prism_val_holdout: 0`, every training image used, as the
original code does) and test evaluated EVERY round for every arm (`prism_eval_schedule: every`, RNG-isolated).
Nothing is chosen on these runs.
**Seeds** 5-9 (r500: 5-7), fresh: no selection used them.
**Arms** (8 files per setting; Fed-PLoRA is NOT ready: no port exists in the repository, so it is not in this plan):
- fedhello_original: the unmodified original code path (main.py: ffm_fedavg + depthffm_fim ->
  algorithms/engine/ffm_fedavg_depthffm_fim.py; its own global schedule, freeze and LR handling). main.py adds
  only logging: a run_meta.json sidecar (seed, round, device, host, job), the `[PRISM] run_dir` line and link the
  sbatch reads, and a per-job log-dir suffix so two jobs never append to one exp_log.txt.
- fedhello_fixed (ablation): Fed-HeLLo through the fedprism engine with the shared fix flags and private schedule.
- fedhello_fedavgm_m05, fedhello_fedavgm_m09; fedhera_m1, fedhera_m2; fedprism (= S2, frozen flags).
**Endpoint** test accuracy, mean of the last 10 rounds (the original engine prints 3 decimals; its last-10 mean is
read from exp_log.txt). Pairs by (setting, seed), both runs complete and on the same device model.
**Primary family**: S2 - fedhello_original and S2 - fedhello_fixed; each SIGNIFICANT only if margin >= 0.010,
one-sided paired t-test p < 0.05 after Holm across the 4 confirmation settings, and bootstrap 95% CI lower bound > 0
(read here as one Holm family over the 4 settings per primary comparison). Secondary, same rules: vs FedAvgM m05 /
m09, vs FedHera M1 / M2. `python scripts/analysis/significance.py log/ --confirmation` (FedPRISM defaults to
fedprism_s2). Seeds 0-4 stay development results (S2b, S2j as ablations there).
**Devices and packing.** Every (setting, seed) group on ONE device model; groups alternate L40S / RTX6000, so half
the groups run on RTX; at most 2 arms per job on every model (conf file). 72 jobs (18 groups x 4 jobs: 7 arms
in pairs). FedHera has no measured memory or time: run `cp10_memcheck` with fedhera_m1 and the `fedhera_smoke`
setting before submitting.
**Planner** (prints the commands and the projected GPU-hour TOTAL from the measured runs in log/; with no measured
run on a device model it uses the flagged 03:00:00 default, which is wrong for confirm_r500):
`python scripts/analysis/plan_cp10_hours.py --groups confirm_main:5,6,7,8,9 confirm_budget_3_6_12:5,6,7,8,9 confirm_k5:5,6,7,8,9 confirm_r500:5,6,7 --arms fedprism:fedhello_original:fedhello_fixed:fedhello_fedavgm_m05:fedhello_fedavgm_m09:fedhera_m1:fedhera_m2 --pack --measured log/ --models L40S:RTX6000`

## Frozen method specification: the FedPRISM (S2) server step (consolidated 2026-12-15, patch 0022)
Consolidated, for the code validation (docs/VALIDATION.md V3, V9), from the FedPRISM spec PART 1 (§1.3-§1.5 D, E)
and its recorded revisions (8: relative lambda* guard; 9: Kalman R from the pooled dispersion; 10 / 10.1: per-tier
dispersion for lambda*, the default; 11: adaptive Q with clamp, scale-free EMA start) and the S2 decision above.
Nothing here is a new rule; where the original spec text and a revision differ, the revision is stated.
Notation per round t and layer j: S_t the selected clients; omega_i = 1 / |S_t| (`weighting: uniform`; n_i / sum n
for `samples`); pi_ij the client's inclusion probability of layer j; the layer vector of a client is the
concatenation of its lora_A and lora_B deltas (trained minus global) of the query and value modules of block j, in
float64; C_j = clients that uploaded layer j (a client uploads all or none of a layer's tensors).
1. |C_j| = 0: nothing is applied; if the Kalman state is initialised, P <- P + Q.
2. Weights over C_j: w3_i = omega_i / sum_C omega; wh_i = (omega_i / pi_ij) / sum_C (omega / pi). A3 = sum w3 D,
   AH = sum wh D.
3. Statistics, only when |C_j| >= 2 (EMA with beta_agg = 0.9; the FIRST observation sets the value, no prior):
   sigma2 <- EMA(sum_i ||D_i - mean D||^2 / (|C_j| - 1)) (pooled);
   per tier (default): sigma2_tier <- EMA(sum over tiers of within-tier squared deviations / (|C_j| - number of
   tiers present)), not updated when that denominator is < 1;
   s2 = sigma2_tier if it has been observed, else the pooled sigma2;
   b <- EMA(max(||AH - A3||^2 - s2 * sum (wh - w3)^2, 0)).
4. Blend (adaptive): lambda = 0 before the first statistics; else
   num = b + s2 (sum w3^2 - sum w3 wh), den = b + s2 sum (wh - w3)^2,
   lambda = 0 if den <= 1e-12 (b + s2 sum (w3^2 + wh^2)) (relative guard), else clip(num / den, 0, 1).
   wf = (1 - lambda) w3 + lambda wh; A = sum wf D (the measured update z).
5. S1 value (closed gate): with |C_j| >= 2, v = (sum ||D_i - mean D||^2 / (|C_j| - 1)) * sum wf^2 (same round),
   s1 = max(0, 1 - v / ||A||^2) (s1 = 1 if ||A|| = 0); S1 output = s1 A; with |C_j| < 2 the S1 output is A.
6. Gate: if the previous round's A of this layer exists with the same shape and both norms are > 0, append
   cos(A_t, A_t-1) to a history of at most the last 20 values; store A_t as the previous A. Open iff at least 5
   values and the one-sided one-sample t statistic mean / (sd / sqrt n) (sd with ddof 1) exceeds the 0.95 quantile
   of t with n - 1 df (sd = 0: open iff mean > 0).
7. Kalman (prism_kalman true; kmin 0.2, trust 2.0, rho 0.05). State x (float32, the layer vector shape), P, Q, Q_raw.
   Not yet initialised: if the pooled sigma2 exists, R = sigma2 * sum wf^2, x <- A, P = Q = Q_raw = R, initialised.
   The output this round is the S1 output if the gate is closed, else A.
   Initialised: R = sigma2_pooled * sum wf^2 (revision 9); P_pred = P + Q; K = max(P_pred / (P_pred + R), kmin)
   (K = 1 if P_pred + R <= 0); innov = A - x; x <- x + K innov; P <- (1 - K) P_pred;
   Q_raw <- (1 - rho) Q_raw + rho (||innov||^2 - R - P_prev); Q = max(Q_raw, 1e-3 R);
   Kalman output = x * min(1, trust ||A|| / max(||x||, 1e-12)); x is stored in float32 after the update.
   Applied: Kalman output if the gate is open, else the S1 output. The filter runs in every round with |C_j| >= 1,
   whatever the gate.
8. Application: global LoRA tensors of layer j <- global + the applied vector (split back per tensor).
   Classifier head (`modules_to_save`): plain average over the clients that uploaded it, pi = 1; in the default
   regime no client uploads it, so it never changes.

## Validation clarifications (2026-12-15, patch 0022; wording only, no method or protocol change, before any confirmation run)
From the independent review (docs/VALIDATION.md V9; each describes what the code already did in every run):
- Confirmation, "RNG-isolated": holds for every arm run through the fedprism and FedHera engines. fedhello_original is
  the unmodified original code: its test evaluation and FIM pass draw from the training RNG, and its client schedule
  is the global np.random stream, as in the published code. S2 - fedhello_original therefore measures FedPRISM plus
  the original code's schedule, substring-freeze bug and RNG handling; S2 - fedhello_fixed isolates the method.
- Confirmation, "fedhello_fixed (ablation)": describes the arm (Fed-HeLLo with the shared fixes); its comparison with
  S2 is in the primary family as pre-registered.
- Frozen spec item 6, "the previous round's A": the A of the last round in which the layer had contributors (a round
  with no contributor leaves the stored A unchanged).
- Frozen spec item 8, head: the engine never uploads the head into the FedPRISM aggregator; with aggregate_head false
  (every confirmation arm) the head never changes; with aggregate_head true (E3 runs only) the engine applies the
  sample-weighted FedAvg of patch 0008.
- significance.py --confirmation also prints a pooled-over-settings row: it is not pre-registered and is not a claim.

## FedPRISM-D on the S2 base: plan (2026-12-15, patch 0023; plan only, nothing submitted, nothing run)
Status: an OPTIONAL extension of the frozen FedPRISM (S2). It does not change S2, the confirmation (seeds 5-9) or
its claims. Order: after the code validation (V1-V9) passes; it may run alongside the confirmation but uses none of
its seeds. Configs exist already (sweep_E1/E3/E5/E7 `cp10_fedprism_d_b{025,05,075,09}.yaml` = S2 + Mime-Lite-style
local step, `prism_d_smoke`); no new config, flag or code is needed for D0-D3.
**D0 smoke and memory (engineering, no result).** `prism_d_smoke`, 3 rounds, S2-base arms only
(fedprism_d_b05, fedprism_scaffold), then `cp10_memcheck` on sweep_E5 (drift on doubles memory) before packing:
`GPU=L40S SETTING=prism_d_smoke SEED=0 PACK=1 TIME=01:00:00 ARMS=fedprism_d_b05:fedprism_scaffold scripts/sbatch/submit_cp10.sh`
**D1 beta (development; validation only).** sweep_E5 (E = 5), seed 0, arms fedprism (= S2, beta 0 point) and
fedprism_d_b025 / b05 / b075 / b09. Choice: `python scripts/analysis/select_cp10.py log/ --protocol prism_d_beta`
(pooled val last-10, no-collapse rule, ties to the smaller beta). If the S2 arm (beta = 0) is chosen, FedPRISM-D is
switched off and D2-D4 do not run; this is reported as the result.
Planner: `python scripts/analysis/plan_cp10_hours.py --groups sweep_E5:0 --arms fedprism:fedprism_d_b025:fedprism_d_b05:fedprism_d_b075:fedprism_d_b09 --pack --measured log/ --models L40S`
**D2 success check (development; amended criterion of patch 0017, unchanged).** Chosen beta vs fedhello, sweep_E1
and sweep_E5, seeds 1-3, one device model per (setting, seed): C1 lower global_drift, C2 no collapse in rounds 1-20,
C3 higher val; SUCCESS only if all hold at both E.
`python scripts/analysis/fedprism_d_check.py log/ --arm fedprism_d_b<chosen> --seeds 1 2 3 --settings sweep_E1 sweep_E5`
Planner: `python scripts/analysis/plan_cp10_hours.py --groups sweep_E1:1,2,3 sweep_E5:1,2,3 --arms fedhello:fedprism_d_b<chosen> --pack --measured log/ --models L40S:RTX6000`
(sweep_E5 seed 0 runs of D1 are not reused: they chose beta.)
**D3 drift sweep (descriptive, patch 0019, unchanged)** with `--base s2 --beta <chosen>`.
**D4 paper claim (only if D2 is SUCCESS; to be pre-registered by Yasmeen before any D4 run; proposal only).**
A FedPRISM-D claim needs its own fresh seeds, none used before: proposed seeds 10-14. Proposed settings: sweep_E1 and
sweep_E5 copied without the hold-out and with every-round test (as the confirm_* settings), arms fedprism_d_b<chosen>,
fedprism (S2), fedhello_fixed; primary comparison D - S2 (the extension's added value), Holm over the 2 settings, the
same bar as every comparison (margin >= 0.010, one-sided paired t, bootstrap 95% CI lower bound > 0); global_drift
reported. Before D4 runs: the client-side D step gets its own validation item (the V3 reference covers the server
step only; tests/test_cp10d_prism_d.py covers the D update at unit level).
**Not claimed from D1-D3.** Any D result from seeds 0-3 is development and is reported as such.

## Confirmation status and verdict command (2026-12-16, patch 0025; no protocol change)
Submitted 2026-12-16 11:23 (submit_confirm.sh, 72 jobs). FedHera crashed at start-up on peft 0.10.0 (docs/FEDHERA_PORT.md
"peft version"); the 18 fedhera_m2-only jobs were cancelled; fedhera_m1 crashed inside its jobs with
fedhello_fedavgm_m09, which continues. All other arms run unchanged. After the FedHera smoke
(`scripts/sbatch/fedhera_smoke.sbatch`, L40S and RTX6000) passes, fedhera_m1 + fedhera_m2 are re-run packed, one job per
group, each group on its submit_confirm.sh device model: `python scripts/analysis/fedhera_resubmit.py --smoke
L40S=log/fedhera_smoke_<job> RTX6000=log/fedhera_smoke_<job> --log log/` prints the commands (TIME from the smoke).
A crashed fedhera_m1 run stays in log/ as an incomplete run; the analysis keeps the later (resubmitted) run of the same
(setting, arm, seed) and warns.
**Verdict command** (once every run has finished):
`python scripts/analysis/significance.py log/ --confirmation`
(FedPRISM = fedprism_s2; settings and seeds fixed by `--confirmation`: confirm_* seeds 5-9, confirm_r500 5-7.)
A comparison gets a verdict only when ALL its pre-registered pairs (18 per comparison) are complete and on one
device model; otherwise it prints "FAMILY INCOMPLETE ... WITHHELD" (Holm is defined over the whole family; this
implements the pre-registered family, it does not change it). The primary family (vs fedhello_original, vs
fedhello_fixed) does not depend on the FedHera arms; the FedHera comparisons stay WITHHELD until their resubmitted
runs finish, and the same command is simply run again.

## FINAL CONFIRMATION result (2026-12-18, recorded verbatim; source confirm_results.txt in Yasmeen's repo root)
Recorded as reported by Yasmeen, verbatim; no method change follows from it.
"Final confirmation (confirm_results.txt in repo root) - record verbatim in docs/PRISM.md, no method changes:
vs fedhello_original: main +10.8, budget +17.8, r500 +9.4 SIGNIFICANT; k5 +5.0 n.s.
vs fedhello_fixed: budget +3.1 SIGNIFICANT; main +1.7, r500 +3.9, k5 -2.6 n.s.
vs fedavgm_m05: all n.s. (main -0.5, budget +1.5, k5 -6.0, r500 +2.0).
vs fedhera_m1: main +11.0, budget +11.9, r500 +12.8 SIGNIFICANT; k5 n.s.
vs fedhera_m2: FedPRISM is 9-26 points WORSE everywhere -> pre-registered "beats FedHera" NOT met."
Her results log (2026-12-18) gives the paired margins in points with 95% CIs where stated:
| Baseline | main | budget_3_6_12 | k5 | r500 (n=3) |
|---|---|---|---|---|
| Fed-HeLLo original code (PRIMARY) | +10.8 sig [8.3, 13.3] | +17.8 sig [12.0, 23.6] | +5.0 n.s. [-6.1, 12.4] | +9.4 sig [7.7, 11.7] |
| Fed-HeLLo + our fixes (PRIMARY, ablation) | +1.7 n.s. [-0.0, 3.3] | +3.1 sig [1.6, 4.5] | -2.6 n.s. | +3.9 n.s. (p_holm 0.095) |
| FedAvgM m0.5/lr0.5 (on fixed Fed-HeLLo) | -0.5 n.s. | +1.5 n.s. | -6.0 n.s. | +2.0 n.s. |
| FedAvgM m0.9/lr0.1 | +7.8 sig | +18.7 sig | +3.9 n.s. | +1.7 n.s. |
| FedHera M1 (matched upload) | +11.0 sig | +11.9 sig | +2.6 n.s. | +12.8 sig |
| FedHera M2 (native tiers, ~4x upload) | -15.0 | -25.9 | -21.4 | -9.4 |
Her readings, verbatim: "Most of that gain comes from the framework fixes (freeze fix etc.); FedPRISM's own aggregation
contribution over fixed Fed-HeLLo is significant only in budget (+3.1); main +1.7 just misses the bar." "FedPRISM is
level with simple server momentum (FedAvgM m0.5) on fixed Fed-HeLLo." "Pre-registered "beats FedHera" (needs M1 AND
M2) is NOT met". Next: resource audit of every arm per tier (docs/RESOURCES.md); no accuracy runs.
