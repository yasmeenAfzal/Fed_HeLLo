# FedHera baseline: porting plan (CP-10d 0008 D).

Status (CP-10d 0018): ported; see docs/FEDHERA_PORT.md for the equivalence notes and every deviation. Where this
plan and FEDHERA_PORT.md differ (M1 budgets derived per setting, round-0 rank cap, safety 1.0 for M1), FEDHERA_PORT.md
is what the code does.

Source: FedHera, "Towards Drift-Resilient Federated Fine-tuning with Heterogeneous Resources" (ICML 2026),
https://github.com/shock-xiaoke/FedHera, Apache-2.0 (`source-code/LICENSE`). Read at commit
13ea5c1aa3741b0021a7fe0bce5cfaea390df072 (2026-06-17). This plan is written from the code at that commit; the
paper's numbers were not checked and are not quoted.

## 1. Pin (to run once, after approval)
```
cd /projects/sciences/computing/afzya097/Fed_HeLLo
git submodule add https://github.com/shock-xiaoke/FedHera third_party/FedHera
git -C third_party/FedHera checkout 13ea5c1aa3741b0021a7fe0bce5cfaea390df072
git add .gitmodules third_party/FedHera && git commit -m "Pin FedHera 13ea5c1 (reference only, not imported)"
```
The submodule is reference only: it is never imported and never edited (as the vendored Fed-PLoRA). Ported code
goes to new files with an Apache-2.0 attribution header naming the file and commit it came from.

## 2. Why a port and not their code
- Their stack is torch 2.5.0, peft 0.5.0, transformers >= 4.45 (requirements.txt); the fedhello env has torch
  2.0.1, peft 0.4.0, transformers 4.31. Nothing may be installed in fedhello, so their code cannot run there.
- Their code is causal-LM only (HF Trainer, prompt templates, text tasks: GSM8K, Alpaca, BoolQ, ...). There is no
  ViT / CIFAR-100 path to reproduce.
So FedHera is re-implemented as a new engine on our stack (same data, partition, schedule, val hold-out,
evaluation, logging and drift metrics as every other arm), keeping their algorithm.

## 3. What must be ported (file: function at 13ea5c1)
1. Server dense aggregation, `fed_utils/model_aggregation.py: FedHera`. Server keeps a dense Delta W per module
   (query, value of 12 layers: 24 x 768 x 768). Mode `unbiased` (the paper-style example in their README):
   Delta W <- Delta W + sum_i w_i (B_i A_i s_i - B_push,i A_push,i s_push,i), w_i sample-weighted (normalised n_i),
   over the selected clients; round 0 falls back to `original` (Delta W = sum_i w_i B_i A_i s_i), as in their code.
2. SVD downlink, same function: per module SVD of Delta W; client i gets the first r_tot,l components as
   B = U sqrt(S r/alpha), A = sqrt(S r/alpha) Vh.
3. Water-filling rank allocator, `fed_utils/rank_allocator.py`: `allocate_r_tot_for_client` (greedy on
   sigma^2 / download bytes per column) and `allocate_r_main_for_client` (greedy on sigma^2 / weighted time-memory
   cost, weights from the remaining budget ratios). Pure numpy: ported verbatim.
4. Prefix-gated training, `fed_utils/adaptive_peft.py: install_lora_frozen_tail`: the trainable adapter has rank
   r_main,l per module; the tail (components r_main..r_tot) is a frozen buffer added by a forward hook with the same
   scaling alpha / r_tot and the same dropout. peft 0.4 has no rank_pattern, but `LoraLayer.update_layer(adapter,
   r, alpha, dropout, init)` exists, so per-module ranks are set the way their `modify_adapter` does. A gradient
   mask on a full-rank adapter (their older `apply_lora_prefix_mask`) is NOT used: our local AdamW has weight decay
   0.01 by default, which would decay the masked tail.
5. Adaptive Tail Warm-up (ATW), same files: after each aggregation, for EVERY client that has ever uploaded
   (`all_client_ids` = all clients in `main.py`), s_i = cos(its latest uploaded full product, new Delta W) is
   recomputed and stored with t_i = the current round; at download lambda_i = 1 - exp(-(1 + s_i 0.9^(t - t_i))
   (t + 1) / T), T = 2, clipped to [0, 1]; the tail factors are scaled by sqrt(lambda_i)
   (`load_weight_fedhera_if_exists`). The port keeps each client's latest upload on the host to reproduce this.
6. Budgets, `main.py: calculate_dynamic_budgets`: per client B_down (bytes), VRAM (64000 MB, never binding),
   step_ms (1.7e-4 ms per parameter-column); tiers Low (r_main 4, r_tot 32), Medium (8, 48), High (16, 64) as
   all-layer rank equivalents with a 1.1 safety factor.
7. Upload: the client uploads its full adapter, prefix and frozen tail (`get_lora_state_with_frozen_tails`).
   Their traffic accounting counts the download only; the port logs both directions.
Not ported: HF Trainer, prompt templates, text evaluation, their oracle drift (we have our own, 0008 A), the
profiling code, the `uniform` / `random` allocator ablations (can be added later).

## 4. Mapping to our setting
Unit: one rank-1 column of one module = 768 + 768 = 1536 parameters. Fed-HeLLo tiers (RoC 6:3:1) upload r = 16 on
query and value of 6 / 9 / 12 layers: 192 / 288 / 384 columns, i.e. an all-layer (24 modules) rank equivalent of
8 / 12 / 16. FedHera's native tiers in columns: r_tot 32 / 48 / 64 -> 768 / 1152 / 1536 (4 x ours);
r_main 4 / 8 / 16 -> 96 / 192 / 384.

Clients keep our tier assignment (RoC 6:3:1, the same clients in the same tier as in every other arm), not
FedHera's setting_A / setting_B draws.

- M1, primary, matched upload (the fair form asked for): native rank-heterogeneous form, all 12 layers eligible,
  water-filling free to give any module any rank; per-client upload budget = ours (192 / 288 / 384 columns).
  Because FedHera uploads prefix + tail, this caps r_tot at the 8 / 12 / 16 equivalent. r_main budget keeps
  FedHera's native r_main / r_tot ratio per tier (1/8, 1/6, 1/4), so 1 / 2 / 4 equivalent. Caveat stated with
  the result: at matched upload FedHera trains fewer parameters than Fed-HeLLo (96 vs 192 columns at Low).
- M2, secondary, native tiers: Low (4, 32), Medium (8, 48), High (16, 64) as published; reported with its measured
  upload and download bytes (about 4 x ours). High's r_main 16 equals our High's trainable rank.
Both M1 and M2 use sample-weighted aggregation (their rule) and the same `aggregate_head` regime as every other arm.

## 5. Not reproducible or ambiguous in their code (flagged)
- Tier assignment uses `np.random.default_rng(42)` and ignores `--seed` (`del seed`): every seed gets the same tiers.
  (Irrelevant for us: we use our tiers.)
- The `random` allocator ablation uses an unseeded `np.random.default_rng()`.
- VRAM budget 64000 MB is never binding; the time budget is a synthetic constant per column, so r_main is in effect
  a fixed rank target, not a measured compute budget.
- The quantisation scheme (bfloat16 main / nf4 residual) only enters the byte accounting; no quantisation is applied.
- ATW statistics are an in-process dict (lost on restart) and the server writes a push package for every client
  every round (I/O heavy with 100 clients); the port keeps them in memory and builds the push for a client when it
  is selected, from the latest Delta W, which gives the same package.
- Because s_i and t_i are refreshed for every client in the same call that builds the push (t_i = epoch), the
  decay 0.9^(epoch - t_i) is always 1; s_i uses the client's latest (possibly many rounds old) upload. Ported as
  written, flagged.
- `unbiased` mode needs the previous dense state; their round 0 falls back to `original`.
- Their oracle drift uses rank 512, alpha 16 (scale 1/32), dropout 0: not comparable with ours.
- No ViT / CIFAR result exists in the repository, so there is no number to reproduce; the port is checked by unit
  tests against their functions (allocator outputs on random spectra, SVD downlink reconstruction, ATW lambda), run
  in a separate env outside fedhello, only if you allow one.

## 6. FedHera + PRISM aggregation (plan)
In FedHera's update sum, a client that did not train module l (r_main,l = 0) contributes a zero delta to that
module, so the module's update is shrunk by the weight share of the clients that trained it: the same bias that
PRISM's per-layer contributor estimator corrects. Plan:
- FedHera+PRISM-agg: replace step 3.1 by the PRISM per-module estimator over the contributors C_l = {i: r_main,l > 0}
  (adaptive Eq. 3 / Hajek blend and the stage chosen by select_cp10.py), applied to the dense deltas; SVD downlink,
  water-filling, prefix training and ATW unchanged.
- Water-filling makes the inclusion deterministic (pi in {0, 1}), so HT weights are undefined for excluded modules
  and the estimator is unbiased only over the clients that trained the module. Optional second step:
  epsilon-randomised r_main allocation (with probability epsilon a module with r_tot > 0 gets one trainable column)
  so that pi_il > 0 and is known.
- Comparisons (to be pre-registered before runs): Fed-HeLLo, chosen FedPRISM, FedHera M1, FedHera+PRISM-agg M1;
  main and budget_3_6_12; seeds 0, 1, 2; val for any choice; M2 as a secondary table.

## 7. Work items, in order (each its own patch, after approval)
1. Submodule pin (section 1).
2. `utils/fedhera_port.py`: allocator (verbatim), SVD downlink, ATW lambda, dense aggregation; unit tests.
3. `algorithms/engine/ffm_fedhera.py`: prefix/tail adapter on peft 0.4, client loop, byte accounting, the shared
   logging, val hold-out and drift metrics; tiny-config engine test.
4. Configs `cp10_fedhera_m1.yaml`, `cp10_fedhera_m2.yaml`, `cp10_fedhera_prismagg_m1.yaml` in main/ and budget_3_6_12/.
5. Memory check (prefix + tail + dense server state) before packing.
