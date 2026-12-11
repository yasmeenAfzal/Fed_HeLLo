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
arm. Arms: fedhello, the FedPRISM variant chosen by select_cp10.py, fedprism_nokalman (all candidate arm files are
present so the chosen one needs no new file). 100 rounds, the 0007c evaluation flags.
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
