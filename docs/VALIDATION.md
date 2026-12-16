# Code validation of FedPRISM (S2, frozen) before the confirmation runs (patch 0022)

Goal: independent evidence that the code implements the method in docs/PRISM.md exactly, and that the comparisons
are fair. FedPRISM = `fedprism_s2` = `config/experiments/fedprism_cp10/<setting>/cp10_fedprism.yaml` (frozen).
No method was changed for this validation. Only logging was added: the server-step dump hook (off unless
`FEDPRISM_DUMP_DIR` is set) and `partition_sha256` in the run manifests.

**Status.** Every CPU part passes in the sandbox. The GPU parts are in one job, `scripts/sbatch/validation.sbatch`,
which has not been run yet; their results are "pending" below. Confirmation runs start only after that job passes.

**Where the CPU results come from.** Sandbox runs on 2026-12-15, saved in `validation/logs/`. "Tiny setup" means the
real engine on a 12-layer ViT with random weights and fake CIFAR-shaped data, through an offline wrapper. The
wrapper exists only in the sandbox, so those tests skip without it.

## Commands (you run these)

```
# 1. Validation job, L40S (V1-V8 GPU and CPU parts)
GPU=L40S scripts/sbatch/submit_gpu.sh scripts/sbatch/validation.sbatch
# 2. Second device model, determinism and eval isolation only (V6c, V7)
GPU=RTX6000 STAGES=det scripts/sbatch/submit_gpu.sh scripts/sbatch/validation.sbatch
# 3. Bit-exact Fed-HeLLo equivalence on the golden's device model (V5a), the existing job
GPU=$(scripts/sbatch/golden_model.sh) TIME=$(scripts/sbatch/time_from_job.sh 6799840 1.5) \
  scripts/sbatch/submit_gpu.sh scripts/sbatch/step3_equivalence.sbatch
# 4. After jobs 1 and 2: cross-model sizes (V7, report only)
python scripts/validation/v7_determinism.py log/validation_<L40S job>/detA log/validation_<RTX job>/detA --report
```

Job 1 exits 0 only if every stage passes. Its summary is in `validation_<job>.out` and the per-check outputs are in
`log/validation_<job>/`. It uses only development seed 0 and the `_validation` configs. The leading underscore keeps
those runs out of every analysis. CPU tests alone:
`python -m pytest -q -p no:cacheprovider tests/test_validation_v2.py tests/test_validation_v3.py tests/test_validation_v4_v8.py`.

## V1 Estimator maths (Monte Carlo, CPU)

**What.**
- Inclusion probabilities of the water-filling and systematic PPS sampler.
- HT unbiasedness and Hajek bias.
- The lambda* blend.
- The sigma^2 estimate used by lambda*, R and S1.

**How.** `scripts/validation/v1_estimators.py` calls the project's own functions; its docstring states the exact pass
rules.
- **V1a, sampler.** Uses the engine's allocation path: `allocate_client`, and one private generator per round shared
  by the selected clients. Settings: budgets c = 3, 6, 9, 12; three score profiles; 10 or 5 (k5) clients per round;
  100,000 draws each. Each layer is tested with z = (freq - pi) / s.e.
- **V1b, estimators.** Fixed synthetic client deltas, with masks drawn by the real sampler.
  - HT: per layer, a Hotelling T^2 test of the mean error over the layer's coordinates.
  - Hajek: its bias, and whether that bias shrinks as the number of contributors grows.
  - lambda*: against a 1e-4 grid minimiser of the closed-form MSE, on 2,000 random cases.
- **V1c, dispersion.** Unbiasedness of the pooled and per-tier dispersion when sigma^2 is known, plus the coverage of
  the 95% region built from R = sigma2_EMA * sum wf^2.

**Result: PASS** (`validation/logs/v1_seed0.txt`, 100k draws, seed 0).
- V1a: 190 checks with pi < 1. None is outside 3 s.e. (chance allows up to 3); max |z| is 2.75. At c = 12 all
  pi = 1, and every layer was selected in every draw.
- V1b, HT: no layer has p < 0.0027. The minimum p is 0.0755 (10 contributors) and 0.2084 (40 contributors).
- V1b, Hajek: mean |bias| per layer is 0.2296 at 10 contributors and 0.0274 at 40 (ratio 8.39).
- V1b, lambda*: 0 of 2,000 cases fail.
- V1c: every |z| is at most 1.73, and coverage is 0.9515.

**Disclosed change to the test design.** The first version of the HT check counted every coordinate as a separate
z-test. At 10k draws it reported 3 of 72 coordinates outside 3 s.e. The coordinates of one layer share the same
inclusion mask, so they are not independent, and counting them separately is wrong. It was replaced with the
per-layer Hotelling test above before the 100k run. The estimator code did not change.

**Command.** `python scripts/validation/v1_estimators.py --draws 100000 --seed 0`. Job 1 runs it in stage `v1`.

## V2 S2j and Kalman stage (CPU unit tests)

**What.**
- Nesting: shrink factor 1 gives z; shrink factor 0 gives the Eq. 3 average e3; lambda* = 0 gives e3 exactly.
- Gate logic.
- The Kalman predict and update equations against a hand-written 1-D reference.
- Adaptive Q floor and clamp, K_min, trust clip.
- The predict-only step when no client contributes.
- The `_T95` table against scipy.

**How.**
- `tests/test_validation_v2.py`: 4 tests.
- The S2j nesting tests in `tests/test_cp10d_s2j.py` (patch 0020).
- `_T95` must be within 5e-4 of `scipy.stats.t.ppf(0.95, df)`, and gate decisions on constructed histories must match
  the exact quantile.

**Result: PASS.** All tests pass (full suite below).

**Command.** `python -m pytest -q -p no:cacheprovider tests/test_validation_v2.py tests/test_cp10d_s2j.py`

## V3 Independent reference implementation

**What.** A separate numpy implementation of the full S2 server step, `validation/reference_server_step.py`. It imports
no project code; it uses numpy and scipy.stats only, and the exact t quantile.
- It is written from the consolidated spec section of docs/PRISM.md, "Frozen method specification: the FedPRISM (S2)
  server step", items 1-8.
- It is compared with the project's aggregator on dumped real rounds: uploads, masks, pi, n_i, tiers, state before,
  global before and after.

**How.** The dump hook in `prism_average_lora` is active only with `FEDPRISM_DUMP_DIR`. It writes
`server_round%03d.pt` and changes no computation. `scripts/validation/v3_compare.py` checks every layer in two modes:
- *single*: from the dumped state of that round;
- *chained*: the reference carries its own state from round 0.

Both modes require max |applied update difference| <= 1e-6. The test also includes a negative control: changing the
reference's Q rate (rho) must make the comparison fail.

**Limitation.** The reference was written by the same agent that knows the code. It is therefore independent in code,
but not in authorship. V9 is the independent-author check.

**Result, CPU: PASS** (`validation/logs/v3_cpu.txt`).
- Synthetic: 20 rounds, with the gate open in 46 layer-rounds, partial uploads, a round with no uploads, and
  per-tier sigma. Max difference over all layers and rounds is 2.26e-7.
- Tiny engine: 4 real rounds through main.py. Max difference is 1.47e-8.
- The negative control fails as it should.

**Result, GPU: pending.** Job 1, stage `dump`: 12 rounds of S2 on `confirm_main` at seed 0, with every round dumped.

**Command.** `python scripts/validation/v3_compare.py <dump dir> --tol 1e-6`

## V4 Log replay

**What.** Recompute K, P, Q, the gate, the applied branch, ||applied||, and lambda* from the logged quantities, and
check them against the logged values. lambda* uses w3 and wh rebuilt from the logged schedule, the c_i, and pi from
water_fill on the previous round's s_j.

**How.** `scripts/validation/v4_replay.py`. It takes a log tree filtered by arm and setting, or `--run-dir`.
Tolerances: 1e-6 relative; norms 1e-5, because x is stored in float32.

**Result, CPU: PASS** (`validation/logs/v4_v5_cpu_tiny.txt`). On the tiny S2 run, all of these match:
- K 36/36, P 36/36, Q 36/36;
- gate 48/48;
- applied branch 36/36, ||applied|| 48/48;
- lambda 48/48.

The negative control is a corrupted logged K, and it is caught (`tests/test_validation_v4_v8.py`).

**Result, GPU and existing runs: pending.** Job 1 replays:
- the 12-round dump run;
- every existing development run of `fedprism_s2` in log/ (main, budget_3_6_12, k5, r500).

**Command.** `python scripts/validation/v4_replay.py log/ --arms fedprism_s2 --settings main budget_3_6_12 k5 r500`

## V5 Equivalence and invariants

**What.**
- a) With all PRISM stages off, the engine reproduces Fed-HeLLo bit-exactly (goldens, on the golden device model).
- b) Layers that no client uploaded are unchanged, and only uploaded layers are aggregated.
- c) The classifier head never changes in the default regime (`aggregate_head: false`, all confirmation arms). In the
  head-aggregation regime (E3 runs only), the head is the sample-weighted FedAvg documented in patch 0008. See V9
  finding 7.
- d) Bytes up per round match the logged values; bytes down are analytic.

**How.**
- a) `tests/test_equivalence.py` and `tests/test_regression.py` inside `step3_equivalence.sbatch`.
- b)-d) `scripts/validation/v5_invariants.py <dump dir> [<run dir>]`, using the dumps from V3 and the run's
  rounds.jsonl.

**Download bytes are not logged by the main engine.** Only FedPRISM-D logs its extra download. The script prints the
download analytically: global LoRA, fp32, per selected client.

**Result, CPU: PASS.**
- a) The CPU equivalence tests pass against the sandbox CPU golden (4 passed). That golden was captured in the sandbox
  on fake data, so this is not her golden; the bit-exact check on the real golden is job 3.
- b)-d) On the tiny run: unuploaded layers are unchanged, no non-LoRA key changed or was uploaded, and bytes_up equals
  the dumped uploads × 4 bytes in every round (e.g. 344,064 in round 3). head_change_norm is 0 in all 4 rounds.
- Negative control: a logged bytes_up off by 4 is caught.

**Result, GPU: pending.** Job 1, stage `dump`, and job 3.

## V6 Fairness and leakage

**V6a, same configuration, split and schedule within a (setting, seed) group.**
- `scripts/validation/v6_fairness.py` compares, across the arms of each group:
  - the shared arguments (rounds, tau, LR, batch size, budgets, tiers, users, data and non-IID keys, seed);
  - the shared flags (fix flags, schedule, hold-out, evaluation schedule, RNG isolation, head regime, drift, weighting);
  - `partition_sha256`, n_i and tier;
  - the private client schedule (the `selected` sequences).
- For fedhello_original, only seed and round are compared. Its schedule is the global np.random stream by design, and
  its split is checked by V6b.
- Runs made before patch 0022 have no partition hash and are reported as such.
- Tiny result: S2 and fedhello have the same partition hash, schedule and flags (PASS). A changed local_lr and a
  changed hash are both caught.
- On the existing dev runs: pending (job 1, stage `logs`). On the confirmation runs: run it after they finish:
  `python scripts/validation/v6_fairness.py log/ --settings confirm_main confirm_budget_3_6_12 confirm_k5 confirm_r500`.

**V6b, data split and leakage, on real CIFAR-100** (checker revised in patch 0024, see the end of this file).
- `scripts/validation/v6_split.py` rebuilds the data part of every arm config exactly as main.py and the engine do,
  then checks:
  - all arms get the same partition hash, the same FIM indices and the same evaluation set;
  - every set (hold-out, FIM proxy, each client's data) is mapped to indices of the ORIGINAL training split by
    replaying the code's own index steps, and the mapping is verified image by image (pixel hashes);
  - at index level, hold-out, FIM proxy and client data are pairwise disjoint; the evaluation set is the whole test
    split, a separate split;
  - whether a saved split file (`data/dataset/cifar100/cifar100_dict_users.pik`) exists, since load_partition would
    read it.
- It FAILS only on a difference between arms, a mapping that does not reproduce the code's sets, or an index-level
  overlap. Identical images at different indices (CIFAR-100 duplicates) are listed by index pair as dataset facts.
- Tests: `tests/test_validation_v6_split.py` plants 200 duplicate pairs in the training split, a train/test duplicate
  and a test/test duplicate (reported, PASS), and a hold-out that is not removed from the training split (index
  overlap, FAIL). Sandbox smoke run on fake data: `validation/logs/v6_split_cpu_fake.txt`.

**Selection reads validation only.**
- `tests/test_validation_v4_v8.py::test_v6_selection_reads_val_only` replaces every test accuracy with garbage, then
  checks three things:
  - `select()` and `accept_s2j()` choose the same arm and print the same decision text;
  - the FedPRISM-D check returns the same verdict and C1-C3;
  - only the reported test value changes.
- Result: PASS.

**V6c, eval-RNG isolation.**
- Training must be identical with and without evaluation. Run A has test evaluation every round; run C has no
  evaluation at all (sparse schedule, test_every 1000, test_last 0, no hold-out).
- CPU tiny result: all 4 rounds bit-identical in loss, client schedule and all 48 LoRA tensors
  (`validation/logs/v6c_cpu_tiny.txt`). The earlier guard test (`tests/test_cp10d_engine.py`, every vs sparse) also
  passes.
- GPU: pending on both models (jobs 1 and 2, stage `det`).

**What V6 cannot fix.** The original engine's evaluation and FIM pass draw from the training RNG, because its code is
unmodified (V9 finding 1c). Isolation therefore holds for every arm except fedhello_original.

## V7 Determinism

**What.** The same seed on the same device model, run twice, must give identical loss, client schedule and global LoRA
weights in each of 5 rounds. The criterion is bit-identical, not a tolerance. Across device models the size of the
differences is reported, without a pass/fail.

**How.** `scripts/validation/v7_determinism.py A B` compares `lora_r<t>.pt` (`prism_save_lora: 5`) and rounds.jsonl;
`--report` is for the cross-model comparison.

**Result, CPU: PASS.** Tiny setup, 4 rounds: |d loss| = 0 and max |d LoRA| = 0 in every round
(`validation/logs/v7_cpu_tiny.txt`). The test also checks that one changed LoRA element is caught.

**Result, GPU: pending.** Bit-identity on L40S is job 1. RTX6000 is job 2. The cross-model sizes come from command 4.

## V8 The original Fed-HeLLo arm

**What.** fedhello_original runs the unmodified original code, and the seed and GPU it used are recorded.

**How.** `scripts/validation/v8_original.py`, against c9cdb5e ("Add Federated Fine-Tuning series to README").

**Result: PASS, with two files that are not byte-identical** (`validation/logs/v8_sandbox.txt`). The criterion "git
diff of the original files vs c9cdb5e is empty" holds for the files on the original code path:
- ffm_fedavg_depthffm_fim.py, local_solver.py, test.py;
- utils/data_pre_process.py, model_utils.py, log_utils.py, fim_calculator.py, noniid_patitioner.py;
- model/.

It does **not** hold for two files the original path imports. Both differences are stated here:
- `algorithms/solver/global_aggregator.py` is append-only.
  - The base file is a byte prefix of the current one; the only other byte is the newline after the old last line.
  - The four functions the original engine imports have identical source.
  - Importing the appended code leaves the numpy, torch and python RNG states unchanged (checked in a subprocess).
- `main.py` adds lines only: 38 added, 0 removed or changed, in 3 hunks.
  - A run-dir suffix and a run_meta.json sidecar, both logging only.
  - The fedprism and fedhera dispatch.
  - Two `raise` branches for unknown methods, which no valid config reaches.

The resolved config of the original arm differs from the Fed-HeLLo paper config only in the keys below; the
prism_* and fix_* keys are not read by the original engine.
- All settings: round 100 (paper 500) and RoC 6:3:1.
- budget_3_6_12: also budgets 3/6.
- k5: also 5 clients per round.

The seed and GPU of the 2-round validation run come from job 1 (stage `orig`, run_meta.json). For the confirmation
runs, `v8_original.py --logs log/` lists them.

**Command.** `python scripts/validation/v8_original.py --logs log/`

## V9 Independent code review

**What.** A fresh reviewer (a general-purpose Claude agent with no project context) was given only docs/PRISM.md and
the source. It was asked to find:
- any mismatch between the written method and the code;
- any test-set leakage;
- any unfair difference between arms;
- any mismatch between the statistics and the protocol.

It was told not to modify files.

**Findings, verbatim.** `validation/logs/v9_review.md` holds the report, unedited.

**An earlier review.** A review was also run earlier in this patch, before the validation scripts existed. Its text
was not kept, so it is not quoted. Its findings were the same as findings 1 and 7-10 below, plus "download bytes are
not logged" (V5).

**Responses**, numbered as in the report:

1. **MAJOR: fedhello_original differs beyond the method.** Agreed; this is by design, and it is now stated plainly.
   - The arm is the unmodified original code, so its global schedule (b), its substring-freeze bug (a) and its
     non-isolated evaluation and FIM RNG (c) are part of what "original" means. They cannot be removed without
     editing that code, which the rules forbid.
   - This is why fedhello_fixed is the second primary comparison. It isolates the method from these differences.
   - Paper wording should say that S2 - fedhello_original measures FedPRISM plus the original code's freeze bug,
     schedule and RNG handling.
   - (c) The Confirmation text "RNG-isolated" for every arm is inaccurate for this one arm. A clarification is
     recorded in docs/PRISM.md ("Validation clarifications", patch 0022); nothing changes in any run.
   - `is_paired` treats original runs as paired on purpose. The pairing is by (setting, seed) and device model, not
     by shared clients.
   - (d) is declared.
   - (e) V6b checks the original arm's split on real data by rebuilding it through the same load_partition call. It
     is not checked from a logged hash, because the original engine logs none.
2. **MINOR: `_T95` is rounded to 3 decimals.** Agreed. A decision can differ from the exact quantile only when
   |t - crit| < 5e-4. V2 tests the table against scipy within that bound. V3's reference uses the exact quantile and
   matched on every dumped round. No change: S2 is frozen with this table, and every development run used it.
3. **MINOR: the Holm family can shrink below 4.** Agreed. In the confirmation this happens only if a setting has fewer
   than 2 complete pairs, which means runs are missing. The report must then say that the family is incomplete
   rather than read the verdict. No code change was made in this patch, because changing analysis code was not asked
   for. A guard that refuses the verdict when m < 4 is a one-line follow-up if you want it.
4. **MINOR: sd = 0 gives p = 0.** Agreed. With 3-5 real paired differences in accuracy, exactly equal differences do
   not happen in practice, and the margin and CI rules still apply. Noted.
5. **NOTE: a pooled verdict is printed.** Agreed. It is not pre-registered and is not a claim. The primary verdict is
   per setting, with Holm. The paper must not cite the pooled row as a confirmation result.
6. **NOTE: fedhello_fixed is labelled "(ablation)" but is primary.** The primary family was defined by you on
   2026-12-15 as S2 - fedhello_original and S2 - fedhello_fixed. "(ablation)" describes what the arm is (Fed-HeLLo
   with the fixes), not its role in the statistics. The clarification is recorded in docs/PRISM.md.
7. **NOTE: the head rule in item 8 vs the code.** Agreed. In the confirmation regime (`aggregate_head: false`) the
   head never changes in any arm; V5 checks head_change_norm == 0. The item-8 head path in `prism_average_lora` is
   unreachable from the engine. The clarification is recorded in docs/PRISM.md.
8. **NOTE: "previous round's A" means the last round with contributors.** Agreed; that is what the code does, and the
   V3 reference was written the same way. The clarification is recorded in docs/PRISM.md (wording only).
9. **NOTE: accelerate_single_gpu.yaml is not in the tree.** It is the fp16 single-GPU config on Aoraki that every CP-10
   job uses (untracked there), so precision is identical across arms. Job 1 prints the repo state.
10. **NOTE: FedHera differences.** These are part of its method, as declared in docs/FEDHERA_PORT.md. Nothing to change.

The reviewer found no test-set leakage and no mismatch in the S2 server step (items 1-8).

## Job validation_6844639 (L40S) and the V6 follow-up (patch 0024)

**Reported by Yasmeen (2026-12-16).** V1, V3, V4 (15 runs), V5 and V8 PASS; V7 bit-identical on L40S and on
RTX6000. Two failures, V6a and V6b.

**V6a "18 groups, 2 with differences".** Both differences are the fedprism_kalman_v1 runs made before the 0007c
evaluation flags (k5 seed 0, job 6809195; r500 seed 0, job 6808395): every evaluation flag is None.
- Not a method or split issue: those runs are NOT PAIRED (`cp10_runs.is_paired`).
- Decisions: fedprism_kalman_v1 is a candidate only in the CP-10d protocol, whose settings are main and
  budget_3_6_12, so neither run was an input to it; it is not in the s2b_k5 or s2j protocols; significance.py already
  skipped NOT PAIRED pairs ('NOT PAIRED (pre-0007c)'). No decision or significance result used them.
- Checker fix: v6_fairness.py excludes NOT PAIRED runs from the comparison and lists them separately.
- compare_cp10.py now excludes NOT PAIRED runs from every table and paired difference and lists them at the top
  (before, its paired-difference tables included them although its pairing check printed NOT PAIRED).
  Test: `tests/test_cp10_runs.py::test_compare_excludes_not_paired_runs`.

**V6b "split and leakage: FAIL".**
- Confirmation settings: clean (partition, FIM proxy and evaluation set identical across the 7 arms; FIM proxy 0
  overlaps).
- Dataset facts (CIFAR-100, the same for every arm): 2 duplicate images inside the test split; 10 training images
  equal a test image. Recorded in docs/REPRODUCTION.md; not a failure.
- Development hold-out (5,000): "in a client's data: 3", "equal to a test image: 1". The old checker compared pixel
  hashes only, so it could not tell an index overlap from a duplicate image. By construction the hold-out cannot
  share an index with a client: `_load_partition_with_holdout` (ffm_prism.py) removes the hold-out indices from the
  training split (`keep = setdiff1d(arange(N), idx)`) BEFORE load_partition draws the FIM proxy and partitions, so
  every client index and every FIM index is an index of `keep`. The revised checker verifies this on the real data
  (index level, with the mapping checked image by image) and lists the duplicate pairs; its output is the evidence,
  pending the CPU re-run below.
- If the 3 are duplicates (expected from the construction above): no bug, nothing to re-run. Each is a hold-out image
  whose identical copy is in some client's training data; the hold-out is the same 5,000 indices for every arm and
  seed (fixed VAL_HOLDOUT_SEED), so the effect is shared by all arms and is at most 3/5000 = 0.0006 on any run's val
  accuracy and on any paired val difference (also on a last-10 mean).
  - s2b_k5: decided by the no-collapse rule (no eligible candidate), not by a val margin: unaffected.
  - s2j: rejected by the no-collapse rule; its val criterion (0.4283 >= 0.4201, margin 0.0082) is also far outside
    0.0006: unaffected.
  - CP-10d: S2 chosen at pooled val 0.4704; kalman_v1 (0.4718) excluded by collapse, not by val. Among the eligible
    candidates the choice could move only if S2's lead over the next one is within 0.0006 of a boundary (0, or the
    0.001 tie margin if that candidate is simpler), i.e. a lead below 0.0016. That lead is in select_cp10d.txt, not in
    this repository: please check it there.
  - Significance results use test accuracy, not the hold-out: unaffected.
  - Confirmation: no hold-out (`prism_val_holdout: 0`): unaffected.
- If the revised checker reports an index-level overlap instead, that is a real split bug: the fix would be in the
  hold-out split, every development val number would carry the <= 3/5000 bound above, and I report it before anything
  else is run.

**Re-run V6 only (CPU; needs the HF cache; no GPU):**
```
CUDA_VISIBLE_DEVICES="" python scripts/validation/v6_split.py \
  --settings confirm_main confirm_budget_3_6_12 confirm_k5 confirm_r500 --seeds 5 6 7 8 9 \
  --dev main budget_3_6_12 k5 --dev-seeds 0 1 2 3 4 2>v6_split.err \
  | grep -v "smp =>\|shares$\|train split size\|train classes" | tee v6_split.txt
python scripts/validation/v6_fairness.py log/ --settings main budget_3_6_12 k5 r500 | tee v6a.txt
```
or, as a job: `GPU=L40S STAGES=split,logs scripts/sbatch/submit_gpu.sh scripts/sbatch/validation.sbatch`.

**step3_equiv_6844614.** The old script printed one "!! <stage> FAILED" line per failed stage and, at the very end,
"== done <date>, FAIL=<0|1>"; FAIL=0 meant PASS. With the goldens missing, stage 0 printed "!! missing
tests/golden/..._tensors.pt FAILED" and the script went on; the job hit its time limit before the "== done" line, so
that .out has no final verdict line (the stage-0 "!! ... FAILED" lines are the failure). Patch 0024: stage 0 now
stops the job within seconds (exit 3, "== RESULT: FAIL (goldens missing or changed ...)") when a golden is missing
or its checksum fails; every stage prints its elapsed time; the last line is "== RESULT: PASS" or "== RESULT: FAIL
(<stages>)". Time limit: `TIME=$(scripts/sbatch/time_from_job.sh 6799840 1.5)` reads the elapsed time of job 6799840
from sacct, multiplies by 1.5 and rounds up to the minute (it refuses a job that did not COMPLETE); submit_gpu.sh
passes it as --time.
