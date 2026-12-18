# Resource audit of the CIFAR-100 confirmation arms (CP-10d 0026, Stage A)

Scope: the seven confirmation arms (fedprism = frozen S2, fedhello_original, fedhello_fixed, fedhello_fedavgm_m05,
fedhello_fedavgm_m09, fedhera_m1, fedhera_m2) in the four confirmation settings. No new accuracy run. No method code
changed. Every number in the final tables comes from one of three sources, and each table says which:

| source | what | how |
|---|---|---|
| LOGGED | test accuracy; bytes_up per round (fedprism engine); bytes_up / bytes_down and per-client r_tot, r_main, modules_trained (FedHera); n_i and tiers (manifests); selected clients | `scripts/resources/resource_audit.py log/` |
| ANALYTIC | Fed-HeLLo-family bytes, parameter counts, FLOPs | `scripts/resources/flops.py` (pure arithmetic, tested against the real model) |
| MEASURED | peak GPU memory of one client's local training | `scripts/sbatch/resources_profile.sbatch` -> `profile.json` |

The numbers written in THIS file are the analytic ones (computed in the sandbox with the scripts above) and the
outcome Yasmeen reported from her run of the audit (quoted, with her numbers, in the next section). The full logged and
measured tables are in her `resources_audit.md` (step 2 below).

## Stage A outcome and framing (decided by Yasmeen, 2026-12-18)

- **Framing: communication-constrained.** Peak memory of local training is dominated by activations and is nearly
  equal for all arms as the code runs: in her profile FedHera's peak is +3.5% over the Fed-HeLLo-family client's. This
  is expected from the code: every arm back-propagates to layer 0 (see "Key fact" below), so the activations of all 12
  layers are kept by every arm, and the LoRA factors, gradients and AdamW states are a few MiB.
- **No arm is said to violate a memory budget.** The fit checker uses a tolerance of 5% of the budget (FITS = peak <=
  1.05 x budget; `resource_audit.FIT_TOL`), so that fedhello_original passes its own budget, and it reports every
  overshoot in MiB and %. The verdict is the as-implemented reading; the true-freezing numbers are context only (they
  describe a loop no arm runs).
- **Download.** FedPRISM downloads more than FedHera M1: 23.6 vs 14.6 MB per round in her audit. Reason: a
  Fed-HeLLo-family client must receive the global LoRA of all 24 modules at rank 16 (2,359,296 bytes per client,
  whatever its tier), while a FedHera client receives only its r_tot SVD components (M1: 8 / 12 / 16 all-module ranks
  in main). Upload per tier is matched by construction of M1.
- The second (RTX PRO 6000) profile is optional: allocated memory is device-independent at this precision.

## Commands (you run these)

1. Memory profile, one short GPU job (29 configurations x 3 local steps at batch 128, fp16 via accelerate; nothing
   else runs on the GPU). The time limit (45 min) is NOT from a measured run (no earlier job runs this script); it is
   a generous ceiling for 87 training steps of ViT-base plus model loading. If you want the RTX PRO 6000 numbers too,
   submit the second line as well (allocated memory should match across devices up to cuBLAS workspace; the job
   reports both).

   ```
   GPU=L40S    scripts/sbatch/submit_gpu.sh scripts/sbatch/resources_profile.sbatch
   GPU=RTX6000 scripts/sbatch/submit_gpu.sh scripts/sbatch/resources_profile.sbatch     # optional
   ```
   FedPRISM at LoRA rank 32 / 64 (Stage B1b, docs/PRISM_R.md): add `RANKS="32 64"` (8 more configurations).
   Pass line: `== PROFILE PASS (log/resources_profile_<job>/profile.json)` (last line of `resources_profile_<job>.out`).

2. Audit (login node, CPU, reads logs only, seconds):
   ```
   python scripts/resources/resource_audit.py log/ --profile log/resources_profile_<job>/profile.json --out resources_audit.md
   ```
   (Add a second profile.json after `--profile` if you ran the RTX6000 job.) Sections A-D below are what it prints.

3. Tests (CPU, ~10 s): `python -m pytest -q tests/test_resources.py`

## Key fact from the code: what "freezing" means in this code base

Both the original `LocalUpdate.lora_tuning` (algorithms/solver/local_solver.py) and `LocalUpdateExactFreeze`
(algorithms/engine/ffm_prism.py, used by fedprism, fedhello_fixed, m05, m09 and FedHera) put the LoRA factors of the
layers a client does NOT train in an AdamW group with `lr = 0`, but leave `requires_grad = True`. Consequences, as the
code runs:

- every Fed-HeLLo-family client computes gradients for all 24 LoRA modules (+ the head) and AdamW keeps state for all
  of them, whatever its tier;
- the backward pass always reaches layer 0, so activations of all 12 layers are kept;
- the tiers therefore differ in UPLOAD (and in which weights change), not in local memory or compute.

`test_profile_tiny_cpu` checks this through the arms' own code (gradient counts identical for k = 6 and k = 12).
Because of this, the "budget" of a tier has two readings, and the audit reports both:

- **As implemented**: the memory this code uses to train k layers = the memory of a 12-layer client (all tiers equal).
- **True freezing** (the premise of the setting: a low-tier device can afford fewer trained layers):
  `requires_grad = False` outside the k layers. The memory then depends on WHICH k layers: least when they are the top
  k (no backward below layer 12-k), most when the set contains layer 0 (backward through everything). The Fed-HeLLo
  allocator (bone prior, FIM) can give a client a set containing layer 0, so a device of that tier must be able to hold
  the "with layer 0" case; the top-k case is the most favourable budget. Both are measured (configurations
  `true_k{k}_top`, `true_k{k}_with0`; this loop exists only in the profiler and is labelled hypothetical).

FedHera trains a prefix on all 24 modules (rank max(1, r_main); a rank-1 zero prefix where r_main = 0) and adds a frozen
tail through a forward hook, so its backward always reaches layer 0 and the hook keeps one more dropout(x) input per
module. Its memory is measured with the real `PrefixTail` and `LocalUpdateExactFreeze`.

A side fact of the original code (CP-0 4.7, unchanged): its substring rule also freezes layer 10 when 0 or 1 is
excluded and layer 11 when 1 is excluded, so it UPLOADS k layers but UPDATES between k-2 and k of them (k = 3: 1-3,
k = 6: 4-6, k = 9: 7-9, k = 12: 12; `original_updated_range`).

## Definitions

- **Peak GPU memory**: `torch.cuda.max_memory_allocated` over one client's local-training call (3 steps, batch 128, fp16
  autocast, fp32 master weights), minus anything else still resident (reported; expected about 0). Includes the client
  model's parameters (about 330 MiB: ViT-base has about 86 M fp32 parameters; the exact value is reported as "client model resident"), gradients, AdamW states, activations
  and workspace. Components: grads + AdamW = 12 bytes per parameter that received a gradient (analytic: 4 grad + 8 Adam);
  activations + workspace = peak - before - grads/AdamW. The engines also keep the global model on the same GPU while a
  client trains (one more model copy); reported separately, not added, because a real device holds one model.
  `peak_reserved` (allocator cache) is also printed.
- **Trainable parameters**: "updated" = parameters the optimizer changes (gradient and lr > 0); "with grad" = parameters
  that receive a gradient as the code runs (the lr = 0 group included). The head (classifier: 768 x 100 + 100 = 76,900)
  is trained by every arm, never uploaded (`aggregate_head` false).
- **Layers / ranks trained**: Fed-HeLLo family: k layers at rank 16 on query and value (49,152 LoRA parameters per
  layer). FedHera: per client the logged all-module sums r_main (trainable prefix) and r_tot (prefix + frozen tail) and
  the number of modules with r_main > 0.
- **Bytes**: fp32 (4 bytes per element). Up = the factors a client sends; Fed-HeLLo family: k x 196,608 bytes (logged
  `bytes_up` is cross-checked against this sum for every round of the fedprism-engine arms; the original engine logs no
  bytes, analytic). Down = what a client must receive to train: the global LoRA of all 24 modules, 2,359,296 bytes
  (frozen layers' LoRA still enter the forward); FedHera: the logged `bytes_down` (r_tot SVD components per module;
  nothing in round 0). The base model and the fixed head are not per-round traffic.
- **Training FLOPs**: 2 x multiply-accumulates of all matrix products in one forward + backward (linear layers,
  attention QK^T and PV, LoRA factors, patch embedding, classifier); norms, softmax, GELU and the optimizer step are not
  counted. Per client-round = per sample x n_i x tau (tau = 1). Per round = sum over the selected clients (FedHera from
  each client's logged ranks; the original engine logs no selection, so its per-round row is the expectation over its
  uniform selection, marked). The server-side FIM pass of the Fed-HeLLo allocator (rounds 50, 100, ...) and evaluation
  are not training FLOPs and are not counted.

## Analytic values (sandbox, `python scripts/resources/flops.py`)

ViT-B/16 forward without LoRA: 17.563 GMACs per sample (`test_flops_vit_base`; the linear part equals the MACs of
every `nn.Linear`/`Conv2d` called in a forward of the peft-wrapped ViT-base exactly, `test_flops_match_hooked_linears`).

Fed-HeLLo family, per client-round (fedprism, fedhello_fixed, m05, m09; original: see the updated-layer note above):

| layers k | LoRA params updated | params with grad (as implemented) | bytes up | bytes down | GFLOPs / sample as implemented | GFLOPs / sample true freezing, top k .. with layer 0 |
|---|---|---|---|---|---|---|
| 3 | 147,456 | 666,724 | 589,824 | 2,359,296 | 71.38 | 43.79 .. 71.21 |
| 6 | 294,912 | 666,724 | 1,179,648 | 2,359,296 | 71.38 | 52.99 .. 71.27 |
| 9 | 442,368 | 666,724 | 1,769,472 | 2,359,296 | 71.38 | 62.19 .. 71.32 |
| 12 | 589,824 | 666,724 | 2,359,296 | 2,359,296 | 71.38 | 71.38 .. 71.38 |

(params with grad = 24 modules x 24,576 + head 76,900; LoRA params updated exclude the head.)

FedHera tier TARGETS (all-module rank equivalents from `tier_targets`; the real per-client ranks come from water-filling
and are read from the logs by the audit, which supersedes this table):

| arm, setting, tier | r_main / module | r_tot / module | prefix params (sum r_main x 1536) | bytes up = bytes down (r_tot) | GFLOPs / sample |
|---|---|---|---|---|---|
| M1 main low (6) | 1 | 8 | 36,864 | 1,179,648 | 70.94 |
| M1 main mid (9) | 2 | 12 | 73,728 | 1,769,472 | 71.07 |
| M1 main high (12) | 4 | 16 | 147,456 | 2,359,296 | 71.21 |
| M1 budget low (3) | 0.5 | 4 | 18,432 | 589,824 | 70.84 |
| M1 budget mid (6) | 1.33 | 8 | 49,152 | 1,179,648 | 70.94 |
| M1 budget high (12) | 4 | 16 | 147,456 | 2,359,296 | 71.21 |
| M2 low | 4 | 32 | 147,456 | 4,718,592 | 71.66 |
| M2 mid | 8 | 48 | 294,912 | 7,077,888 | 72.18 |
| M2 high | 16 | 64 | 589,824 | 9,437,184 | 72.75 |

Reading of the analytic part only (memory: see the outcome section above): as implemented, every arm's local compute per sample is within 2.7% of every
other's (70.84-72.75 GFLOPs); M1 uploads what the Fed-HeLLo family uploads per tier by construction, and M2 uploads 4x.
Under true freezing a Fed-HeLLo low-tier client could need as little as 52.99 (main) or 43.79 (budget) GFLOPs per
sample; FedHera cannot, because every layer trains. Whether that translates into a memory difference is what the profile
measures.

## Output sections of the audit (filled by step 2)

- **A** Absolute test accuracy, last-10 mean, per arm and setting: mean, SD over seeds, n, seeds (complete confirmation
  runs, seeds 5-9, r500 5-7).
- **B** Per arm and tier: layers / modules updated, LoRA params updated, params with grad, bytes up / down per
  client-round, GFLOPs per sample (as implemented, and the true-freezing range), GFLOPs per client-round (mean n_i of
  the tier).
- **C** Per round, mean over rounds and seeds: MB up, MB down, TFLOPs as implemented and the true-freezing range, and
  the bytes_up cross-check (rounds equal / differ).
- **D** Measured peak memory per configuration, then per setting and tier: the three budgets (as implemented, true top-k,
  true with layer 0), each arm's peak, FITS / DOES NOT FIT with the difference in MiB and %, and a plain verdict list
  for fedhera_m1, fedhera_m2 (and fedprism_r32 / r64 when the profile has them). FITS means peak allocated <= 1.05 x
  budget (5% tolerance); the verdict is the as-implemented reading, the true-freezing columns are context only.

Profile configurations -> arms: `impl_fixed_k{k}_*` = fedprism, fedhello_fixed, m05, m09 (identical local training; they
differ only on the server); `impl_original_k{k}` = fedhello_original; `fedhera_m1_{main,budget}_t{g}`,
`fedhera_m2_t{g}` = FedHera with the tier's rank targets spread as evenly as integers allow (k5 and r500 use the main
tiers). Memory depends on rank only through the LoRA factors and their inputs; the M2 tiers (r_tot 32 / 48 / 64) span
the logged range, so the profile also shows how much rank matters.

## Limits

- Peak memory is for 3 steps on random data; activation memory does not depend on the pixel values, and the peak is
  reached in the first step's backward.
- FedHera's per-module ranks in the profile are the tier targets spread evenly, not one logged client's exact
  allocation; the logged per-client sums are reported in B next to them.
- The FLOP counter cross-check (`torch.utils.flop_counter`) needs torch >= 2.1; with the fedhello env (torch 2.0.1) the
  profile prints "unavailable" and the analytic count stands on `test_flops_match_hooked_linears`.
- Server-side compute (aggregation, SVD for FedHera, FIM for Fed-HeLLo) is not part of this audit.
