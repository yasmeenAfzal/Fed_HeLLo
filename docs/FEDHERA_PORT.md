# FedHera port: equivalence notes and deviations (CP-10d 0018)

Code: `utils/fedhera_port.py` (ported pieces, Apache-2.0 attribution header), `algorithms/engine/ffm_fedhera.py`
(engine, `method: fedhera`). Upstream: https://github.com/shock-xiaoke/FedHera at
13ea5c1aa3741b0021a7fe0bce5cfaea390df072 (2026-06-17), Apache-2.0 (`source-code/LICENSE`). Plan: docs/FEDHERA_PLAN.md.
Nothing here has been run on GPU; no number in this file is a result.

## 1. Pin (reference only, never imported, never edited)
```
cd /projects/sciences/computing/afzya097/Fed_HeLLo
git submodule add https://github.com/shock-xiaoke/FedHera third_party/FedHera
git -C third_party/FedHera checkout 13ea5c1aa3741b0021a7fe0bce5cfaea390df072
git add .gitmodules third_party/FedHera && git commit -m "Pin FedHera 13ea5c1 (reference only, not imported)"
```
The patch does not add the submodule itself (a format-patch cannot carry a gitlink to a repository the sandbox
cannot vouch for); run the commands above once. Each run's manifest records `fedhera_upstream` with the commit.

## 2. What is ported, and how it was checked
| Piece | Upstream (13ea5c1) | Port | Check |
|---|---|---|---|
| r_tot water-filling (download budget) | `fed_utils/rank_allocator.py: allocate_r_tot_for_client` | verbatim | identical r_tot on 300 random spectra vs the upstream file, run once in the sandbox (script outside the suite, upstream not vendored); budget and order invariants in tests |
| r_main water-filling (time / memory) | `allocate_r_main_for_client` | verbatim | identical r_main on the same 300 cases; invariants in tests |
| Budgets per tier | `main.py: calculate_dynamic_budgets` | `tier_budget`, `tier_targets` | tier targets per setting in tests |
| SVD downlink | `model_aggregation.py: FedHera` | `svd_all`, `svd_push` | (alpha/r) B A equals the rank-r truncated SVD (test) |
| Prefix-gated training | `adaptive_peft.py: install_lora_frozen_tail` | `PrefixTail` on peft 0.4 `update_layer` + forward hook | forward = base + scale (prefix + tail), only the prefix trainable, factors returned as copies (tests) |
| ATW | `model_aggregation.py` (`load_weight_fedhera_if_exists`, the s_i / t_i update) | `atw_lambda`, `atw_score` | formula and clipping (test) |
| Unbiased dense aggregation | `model_aggregation.py: FedHera` (mode `unbiased`) | engine, server step | round 0 equals the plain mean (engine test via drift agg_err) |
| Upload of prefix + frozen tail | `get_lora_state_with_frozen_tails` | `PrefixTail.full_factors` | engine test |

## 3. Deviations and things not faithfully reproducible (flagged)
1. Tiers: our tier assignment (RoC 6:3:1, the same clients in the same tier as in every other arm), not their
   `np.random.default_rng(42)` draw (which ignores the seed).
2. Budgets, M1 (primary): r_tot per tier = our upload of that tier spread over all 24 modules (main 8 / 12 / 16,
   budget_3_6_12 4 / 8 / 16 all-module equivalents), r_main = r_tot x their native ratio (1/8, 1/6, 1/4), safety
   1.0 (theirs 1.1, which would exceed our upload by 10%). M2 (secondary) uses their tiers and 1.1 as published.
   At matched upload FedHera trains fewer columns than Fed-HeLLo (main Low: 24 x 1 = 24 module-ranks of training
   vs 12 x 16 = 192 for Fed-HeLLo); stated with any result.
3. VRAM budget (64000 MB) is never binding, as in theirs; the time budget is their synthetic constant per column,
   so r_main is a fixed rank target, not a measured compute budget.
4. Quantisation (bfloat16 main / nf4 residual) enters only their byte accounting, never the tensors. The port logs
   fp32 bytes both ways (`bytes_up`, `bytes_down`) and their download accounting (`bytes_down_fedhera_accounting`).
5. Round 0: their clients start from a plain LoRA of rank `lora_r` before any push; the port uses rank
   `fedhera_r0` = 8 (their default), capped at the tier's r_tot equivalent so M1 never uploads more than our
   budget (main: no cap binds; budget_3_6_12 Low: 4). A is drawn with peft's default bound from a private generator
   (purpose `fedhera_init`), B = 0; the global RNG is not consumed.
6. Global RNG: peft's `update_layer` builds new nn.Linear modules, which draws from the torch RNG; the port saves
   and restores the RNG around it, so data order and dropout follow the same stream as other arms' clients.
7. Modules with r_tot = 0 for a client: theirs keep whatever adapter the previous client left there; the port
   installs a rank-1 zero adapter (no gradient flows into an all-zero A, B pair, so it stays zero). Same for
   r_main = 0 with a tail: zero prefix, frozen tail.
8. Aggregation weights: w_i = n_i / sum n over the selected clients (their sample-weighted rule), not our
   `weighting: uniform`; the flag is kept identical in the config but has no effect in this engine.
9. Unbiased mode subtracts the client's unscaled push (B_push A_push s_push), even when ATW scaled the tail by
   sqrt(lambda); this is their code as written.
10. ATW: s_i and t_i are refreshed for every client that has ever uploaded after each aggregation (t_i = the
    current round), so the decay 0.9^(t - t_i) is always 1 and s_i is the cosine of that client's latest upload,
    possibly many rounds old. Ported as written. A client that never uploaded uses s = 0. Stats live in memory
    (theirs too; lost on restart).
11. The server builds a client's push when it is selected, from the latest Delta W, instead of writing a package for
    every client every round (same content, less I/O).
12. Evaluation: their repository has no global-model evaluation for this case; the port evaluates base weights +
    Delta W (the adapter contributes 0) with the same val hold-out, sparse test schedule and RNG isolation as every
    arm. The classifier head stays frozen unless `aggregate_head` is set (shared condition, E3 judgment).
13. Drift metrics: our DriftTracker (0008 A), not their oracle (rank 512, scale 1/32, dropout 0). The oracle starts
    from base + Delta W; the client delta is the change of the full product (prefix + tail), so `rel_drift_trained`
    and `rel_drift_all` coincide here (every layer is eligible) and are descriptive only (0017 amendment).
14. The `random` and `uniform` allocator ablations are not ported (the `random` one is unseeded upstream).
15. No ViT / CIFAR-100 result exists upstream, so no number can be reproduced; equivalence is at the level of the
    functions above.

## 4. FedHera + PRISM aggregation
FedHera's client side unchanged; per module the server update is the PRISM estimator (`PrismLayerState`, stage
flags of the frozen FedPRISM arm: `cp10_fedhera_prismagg_m1.yaml` = S2, `cp10_fedhera_prismagg_s2b_m1.yaml` = S2b,
pick the one the S2/S2b selection picks) over the clients with r_main > 0 for that module, on the dense deltas.
Water-filling makes inclusion deterministic, so pi = 1 is passed: HT weights are undefined for modules a client was
never allowed to train, and the estimate is unbiased only over the clients that trained the module. Logged:
`prism_contributors` per module per round.

## 5. Configs
- `main/`, `budget_3_6_12/`, `sweep_E1/3/5/7/`: `cp10_fedhera_m1.yaml` (primary), `cp10_fedhera_m2.yaml` (native
  tiers), `cp10_fedhera_prismagg_m1.yaml` (S2), `cp10_fedhera_prismagg_s2b_m1.yaml` (S2b). Same setting file, fix
  flags, schedule and hold-out as every arm.
- `fedhera_smoke/`: the sweep_E5 arms fedhello, fedprism, fedprism_s2b and the four FedHera arms with round 3 (as
  prism_d_smoke). Not a result.
- Tiny CPU configs: `config/experiments/golden/tiny_arm_fedhera_{m1,m2,prismagg_m1}.yaml`.

## 6. Memory (host side, from the code; not measured)
Dense Delta W: 24 x 768 x 768 fp32 = 56.6 MB, plus its SVD each round (about 2x). ATW keeps each client's latest
upload: up to 100 x r_tot columns x 1536 x 4 bytes (M1 High: 384 columns, 2.4 MB per client; M2 High: 1536 columns,
9.4 MB per client), i.e. at most about 0.24 GB (M1) or 0.94 GB (M2) if every client were High. Device memory is one
client model as in every arm, with all 12 layers trainable at rank r_main. The GPU time per round is not known
until the smoke run; take it from that run's `timeline.jsonl` / `rounds.jsonl` `times_s` before packing.

## 7. Smoke (only after the S2/S2b selection is final; not prepared for submission here)
`SETTING=fedhera_smoke` with `scripts/sbatch/submit_cp10.sh`, arms `fedhera_m1:fedhera_prismagg_m1` and
`fedhera_m2:fedhello`, one seed. CPU: `tests/test_fedhera_port.py` (12 tests, 3-round engine runs included with the
offline tiny wrapper).

## peft version (CP-10d 0025)
The confirmation crashed at start-up on Aoraki (confirm_main seed 6, fedhera_m2, RTX6000):
`update_layer() missing 1 required positional argument: 'use_rslora'`. Aoraki's `fedhello` env has **peft 0.10.0**,
whose `LoraLayer.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights, use_rslora,
use_dora=False)` requires `use_rslora`; the port was written and tested against the sandbox's peft 0.4.0
(environment.yml), whose signature ends at `init_lora_weights`. Every other peft use in the port and its engine
(`get_peft_model`, `peft_config`, `lora_A` / `lora_B` / `lora_dropout` / `scaling`, `in_features` / `out_features`,
`.weight` of the LoRA module, `modules_to_save`, forward hooks) works on both versions (checked below).
Fix: `fedhera_port.update_layer_compat` passes `init_lora_weights=False` and, when the installed signature has
them, `use_rslora=False` and `use_dora=False` (peft's plain-LoRA defaults; LoraConfig's defaults are the same);
an unknown required parameter raises instead of being guessed. No algorithm change. Not touched: the env.
Checks, both on peft 0.4.0 and on peft 0.10.0 (the 0.10.0 wheel installed in a separate sandbox directory):
- `tests/test_fedhera_peft_real.py` (no mocks): transformers' ViT-base (pretrained from the local HF cache when present,
  else the same architecture with random weights), the LoraConfig of model_setup, for M1 and M2: round-0 install,
  one local step with LocalUpdateExactFreeze, FedHera aggregation, SVD of Delta W, water-filling, SVD downlink,
  prefix-gated install (frozen tail), one local step, aggregation. Asserts: forward = base + scale (prefix + tail),
  install leaves the torch RNG unchanged, the step moves the prefix and never the tail, Delta W changes only where a
  client trained. On peft 0.10.0 the pre-0025 code fails it with the TypeError above; the fixed code passes.
- `tests/test_fedhera_port.py` and the tiny-engine runs through main.py.
Observed: with the same seed, round-1 losses differ slightly between peft 0.4.0 and 0.10.0 because `get_peft_model`
draws a different amount from the global torch RNG when it builds the model (the dropout stream then starts
elsewhere); with the RNG reset before the step the gradients are identical. Every arm on Aoraki uses the same env,
so this does not affect any comparison.
