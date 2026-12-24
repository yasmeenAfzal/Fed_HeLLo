# Development sweep D: can the method be improved fairly before Stage D? (CP-10d 0046)

Pre-registered 2026-12-23, before any sweep run, with no Stage D run submitted and no Stage D result seen.
Development only: CIFAR-100 setting `main`, development seeds 0-2 (wave 1) and new development seeds 15-19 (wave 2,
amendment below), validation hold-out. No claim of the paper comes
from this sweep; claims come only from the Stage D fresh-seed confirmation (seeds 10-14), run once, method frozen.
Nothing here may change after the first sweep run starts. Nothing is run by Claude; Yasmeen submits.

## Why

The development results so far (docs/b4/prism_r_report.txt, seeds 0-2): the method (`fedhera_prismagg_m2`) scores
67.6 % pooled validation against 66.8 % for FedHera M2 (`fedhera_m2`), +0.84 points; on `main` alone about +0.4, with
seed 2 a loss (67.2 vs 69.1). FedHera M2's own seed-to-seed spread on `main` is about 5 points (64.1 / 67.2 / 69.1).
The B4 full-pool check (docs/PRISM_R.md, seeds 0-4, settings main, budget_3_6_12 and k5), as reported by Yasmeen on
2026-12-23: **+2.44 points pooled** for the method over FedHera M2, **main +1.3**, **k5 +4.1**. (That output is not
in this repository; `record_b4.py --finalize` records it.) So the server-side gain is about 1 point on `main` and
largest on k5.
The two arms share FedHera's client side and differ only in the server aggregation, which so far moves accuracy by
about one point. Yasmeen's target is a gap of at least 5 points. This sweep asks, one change at a time, (1) how
much headroom exists at all, (2) whether FedHera itself gains from tuning, and (3) whether a client-side change,
FedHera-D, adds to PRISM, with every cell of the client x server 2 x 2 measured.

## The one new piece: FedHera-D (utils/fedhera_d.py)

The drift-corrected local step of FedPRISM-D (utils/prism_d.py, mode mime, CP-10d 0016) carried over to FedHera's
prefix-gated factors. One key, `fedhera_d_beta` (default 0 = off: no hook, the client loop runs unchanged).

1. Server, end of round t-1: per module k, the dense update it actually applied (after FedHera's sum or PRISM),
   $\Delta_k$, and $u_k=\Delta_k/\lVert\Delta_k\rVert_F$.
2. Client i in round t, module k with $r^{\mathrm{main}}_{ik}>0$: its trainable prefix $(A,B)$ (first $r^{\mathrm{main}}$
   rows / columns of the pushed factors, LoRA scaling $s$) gets the factor-space image of $u_k$,
   $m_A=s\,B^\top u_k$, $m_B=s\,u_k A^\top$, normalised over the module: $\hat m=m/\lVert(m_A,m_B)\rVert$.
3. Every local step, the prefix gradient $g$ of module k becomes $d=(1-\beta)\,g-\beta\,\lVert g\rVert\,\hat m$
   (the server's descent direction scaled to the current gradient's norm, so the fp16 loss scale does not matter).
   Tail, $r^{\mathrm{main}}=0$ modules, round 0 and modules without a direction are untouched.

**Matched parameters, compute and communication** (all logged per round in rounds.jsonl, printed by the report):
- Parameters: identical (same tiers, same prefix and tail ranks; no new trainable tensor).
- Upload: identical bytes (the B4 rule counts upload bytes).
- Download: plus $r^{\mathrm{main}}(d_{\mathrm{in}}+d_{\mathrm{out}})$ floats per trained module, logged as
  `fedhera_d.bytes_down_extra`. This is at most the prefix share of FedHera's own push (1/8 to 1/4 of its columns) and
  is reported next to every result.
- Compute: no extra forward or backward pass; one norm and one mix per module and step. Memory: one prefix-sized
  tensor per trained module. The 2x memory noted for FedPRISM-D in patch 0023 came from the drift *measurement*
  (an oracle client trained twice), which is off in every sweep arm.
- Status: heuristic, no convergence guarantee (as FedPRISM-D).

## Arms (config/experiments/fedprism_cp10/main/, written by `scripts/analysis/sweep_d.py configs`)

Each config is an existing arm with only the keys listed changed (tests/test_cp10d_0046.py checks this).

**Wave 1, seeds 0, 1, 2 (30 runs; `fedhera_m2` and `fedhera_prismagg_m2` seeds 0-2 exist and are reused):**

| step | arm | base | change | question it answers |
|---|---|---|---|---|
| H | `fedhera_m2_top` | `fedhera_m2` | `heterogeneous_group: [0, 0, 1]` | how much better is FedHera when every client has the top tier (16, 64)? A capacity bound, not a method |
| H | `fedhera_m2_top_iid` | `fedhera_m2` | the same + `iid: 1` | how much better again with IID data (no label skew)? |
| T | `fedhera_m2_lr005` | `fedhera_m2` | `local_lr: 0.005` | is FedHera under-tuned? (equal tuning: FedHera's lr grid, 3 values with the current 0.01) |
| T | `fedhera_m2_lr02` | `fedhera_m2` | `local_lr: 0.02` | as above |
| C | `fedhera_m2_d025`, `_d05`, `_d075` | `fedhera_m2` | `fedhera_d_beta: 0.25 / 0.5 / 0.75` | the client change alone (FedHera's sum) |
| C | `fedhera_prismagg_m2_d025`, `_d05`, `_d075` | `fedhera_prismagg_m2` | `fedhera_d_beta: 0.25 / 0.5 / 0.75` | the client change with PRISM (both changes) |

With the existing `fedhera_m2` (neither change) and `fedhera_prismagg_m2` (server change alone), step C is the full
2 x 2 (client plain / FedHera-D x server FedHera sum / PRISM) at each beta; the report prints, per beta, the client
effect alone, the server effect alone, both, and the interaction.

**Equal tuning.** FedHera gets 3 lr values and, as FedHera-D, the same 3 beta values as PRISM-D; the method's own lr
is not tuned (it uses FedHera's chosen lr in wave 2), which can only favour FedHera.

**Wave 2, seeds 15, 16, 17, 18, 19 (amendment 2026-12-23: new development seeds, validation hold-out, never used
before; not used by any wave-1 choice):** at FedHera's chosen lr, the four arms FedHera, FedHera-D at its chosen
beta, PRISM, PRISM-D at its chosen beta (duplicates dropped). **Every decision arm runs fresh on these seeds**; no run
of the B4 pool (seeds 3-4) or of any earlier stage is reused. At most 4 arms x 5 seeds = 20 runs. The configs of every
lr x beta combination exist already (24 files), so wave 2 needs no new file.

## Pre-registered rules (scripts/analysis/sweep_d.py)

- **Score of a run:** mean validation accuracy of its last 10 rounds. **Collapse:** a round > 2 with
  `val_stats.n_classes_pred == 1`; a collapsing arm cannot be chosen.
- **Completeness and pairing:** every run of a step must exist, be complete (100 rounds) and the runs of one seed must
  share one device model; otherwise the choice or decision is WITHHELD.
- **Wave-1 choices** (pooled over seeds 0-2): lr_F = FedHera's best of {0.01, 0.005, 0.02} (ties to that order);
  beta_F = FedHera-D's best of {0, 0.25, 0.5, 0.75} at lr 0.01; beta_P = PRISM-D's best of the same (ties to the
  smaller beta; beta 0 means the client change is dropped).
- **Decision** (seeds 15-19, `report --final`): candidate = PRISM at (lr_F, beta_P). It is **adopted** as the
  method iff, against the **stronger** (higher mean on seeds 15-19) of FedHera (lr_F) and FedHera-D (lr_F, beta_F):
  its mean score over the 5 seeds is ≥ 1.0 point higher (the Stage D margin), AND the one-sided paired t-test of
  candidate > that arm over the 5 seeds has p < 0.05 (df 4), AND it does not collapse. If the candidate is the frozen method itself
  (lr_F = 0.01 and beta_P = 0), nothing changes. Otherwise the frozen method stays and the result is reported.
- **Headroom (step H)** is reported, not a rule: `fedhera_m2_top − fedhera_m2` and `fedhera_m2_top_iid −
  fedhera_m2` in points. If the top-tier arm is less than 5 points above FedHera M2, a 5-point gain over FedHera M2 on
  this setting would need more than giving every client the largest budget; the report says so plainly.
- **The 5-point target is not a rule.** Rules, margins, baselines, seeds and the metric are fixed above and are not
  changed to reach it. Every arm is reported, including those that hurt the method.

## Order and how Stage D is handled

1. Patch 0045 (S5 amendment 2026-12-23c) applies first; it pre-registers ablations and changes no run.
2. The B4 full-pool check (docs/PRISM_R.md, 2026-12-20) is unchanged. Its runs are not used by the sweep's
   decision (wave 2 runs on seeds 15-19 only).
3. Wave 1, then `report`, then wave 2, then `report --final`.
4. **Hold the held part of Stage D until step 3 ends** (amendment 2026-12-23b below: the sweep-safe part, whose configs
   no sweep outcome can change, may be submitted now; every Stage D analysis is blinded until the method's runs exist).
   - NOT ADOPTED or no change: Stage D goes ahead as frozen (patches up to 0045); this sweep is reported as a
     development result.
   - ADOPTED: one dated amendment of docs/STAGE_D.md, before any Stage D run, names the new method
     (`fedhera_prismagg_m2` + `fedhera_d_beta: beta_P` on every Stage D dataset; CIFAR-100 lr = lr_F for every
     FedHera-family arm, the other datasets keep their set lr for every arm), adds FedHera-D at beta_P as a primary
     baseline (the client change without PRISM) and the frozen method as an S5 arm (the method minus FedHera-D),
     points S5's reference at the new method, and is recorded with `record_b4.py --amend <date>`. B4's own rule and
     record are not edited.

## Commands (Aoraki; you submit)

```
python scripts/analysis/sweep_d.py configs --check
python -m pytest -q tests/test_cp10d_0046.py
# GPU-hours (projection from your logs; the D arms are timed by their plain arm):
python scripts/analysis/plan_cp10_hours.py --groups main:0,1,2 --arms fedhera_m2_top:fedhera_m2_top_iid:fedhera_m2_lr005:fedhera_m2_lr02:fedhera_m2_d025:fedhera_m2_d05:fedhera_m2_d075:fedhera_prismagg_m2_d025:fedhera_prismagg_m2_d05:fedhera_prismagg_m2_d075 \
    --pack --measured log/ --per-arm --factor 1.5 --min-hours 4 \
    --proxy fedhera_m2_top=fedhera_m2 fedhera_m2_top_iid=fedhera_m2 fedhera_m2_lr005=fedhera_m2 \
            fedhera_m2_lr02=fedhera_m2 fedhera_m2_d025=fedhera_m2 fedhera_m2_d05=fedhera_m2 fedhera_m2_d075=fedhera_m2 \
            fedhera_prismagg_m2_d025=fedhera_prismagg_m2 fedhera_prismagg_m2_d05=fedhera_prismagg_m2 \
            fedhera_prismagg_m2_d075=fedhera_prismagg_m2
python scripts/analysis/sweep_d.py hours wave1 log/       # 30 runs, 15 packed jobs, expected / reserved GPU-h
python scripts/analysis/sweep_d.py hours wave2 log/       # up to 20 runs, 10 packed jobs (seeds 15-19)
python scripts/analysis/sweep_d.py submit wave1 log/      # writes submit_sweep_d_wave1.sh (15 packed jobs)
bash submit_sweep_d_wave1.sh
# after wave 1:
python scripts/analysis/sweep_d.py report log/
python scripts/analysis/sweep_d.py submit wave2 log/ && bash submit_sweep_d_wave2.sh
# after wave 2:
python scripts/analysis/sweep_d.py report log/ --final
```

Memory: clients train one after another, so a run's peak is that of its largest client. Every M2 run already trains
top-tier (16, 64) clients, so the top-tier arms do not raise the peak; FedHera-D adds one prefix-sized tensor per
module. The packed-job guard of submit_cp10.sh (2 arms, 18.5 GB each) is unchanged. The top-tier arms train more
columns per client on average, so their rounds take longer than M2's; the planner's proxy times are a lower bound for
them, and `--min-hours 4` with `--factor 1.5` keeps the limits as in Stage B1.

## Amendment 2026-12-23 (CP-10d 0047)

Yasmeen, 2026-12-23, with no sweep result seen. Wave-1 jobs had been submitted (2026-12-24 08:50) but no wave-1 result
had been seen; the amendment changes wave 2 and the decision rule only. The sections above already read as amended.

1. **Decision seeds:** new development seeds **15, 16, 17, 18, 19** (validation hold-out, never used before) replace
   seeds 3-4. Wave 2 runs every decision arm fresh on them; nothing from the B4 pool (seeds 3-4) is reused.
2. **Decision rule:** the same 1.0-point margin, now on the mean over the 5 seeds, **and** a one-sided paired t-test
   (candidate > stronger FedHera arm, df 4) with p < 0.05. Both must hold, plus no collapse.
3. **Why:** the B4 full-pool result (+2.44 pooled; main +1.3, k5 +4.1; seeds 0-4) is quoted next to the seeds 0-2
   result.
4. **GPU-hours:** `sweep_d.py hours wave2 log/` prints wave 2 with the 5 seeds. With the wave-1 choice not yet known
   it prints the bound for 4 distinct arms: **20 runs, 10 packed jobs (2 arms per GPU), 70 GPU-h reserved at
   TIME 07:00:00**; the expected hours come from the measured run times of `fedhera_m2` / `fedhera_prismagg_m2` on
   `main` in log/ (per job the longer of its two runs). Wave 1 is unchanged: 30 runs, 15 packed jobs, 105 GPU-h
   reserved. Expected hours need the logs on Aoraki and are not computed here.
5. Code: scripts/analysis/sweep_d.py (WAVE2_SEEDS, ALPHA, paired_t, hours); tests/test_cp10d_0046.py
   (test_report_rules, test_hours). Nothing else changes.

## Amendment 2026-12-23b (CP-10d 0051)

Yasmeen, 2026-12-23, with no Stage D result and no sweep result seen. It changes the order item 4 only.

1. **Sweep-safe part of Stage D may be submitted now.** `make_submit.py --sweep-safe` (CP-10d 0049) writes
   scripts/stage_d/submit_safe.sh with only the Stage D runs whose resolved configs no sweep-D outcome can change, and
   pins the device model of every (dataset, setting, seed) group in scripts/stage_d/sweep_pins.json. Held, and
   submitted only after the sweep decision (`--sweep-held`): every run of the method arm (`fedhera_prismagg_m2`), all
   of S5, every FedHera-family arm on CIFAR-100, and any FedHera-D arm. `--sweep-held` refuses if a safe run's config
   changed since.
2. **Why this cannot leak a result into the decision:** CP-10d 0050 blinds `stats.py` (and `significance.py
   --stage-d`): until every planned run of the method is complete, it prints only counts of complete runs per arm, no
   metric of any arm, S4 and the descriptive endpoints included. The method's runs are in the held part, so no Stage D
   metric can be shown before the sweep decision is made and the held part has run.
3. **Unchanged:** the decision rule, seeds and waves of this sweep; the ADOPTED / NOT ADOPTED consequences in item 4;
   docs/STAGE_D.md and its frozen hash. The 14-day wall-clock refusal of make_submit applies to `--sweep-held` and the
   full submit, not to the safe subset (CP-10d 0051).

## Amendment 2026-12-24 (CP-10d 0052)

Yasmeen, 2026-12-24, written before any run of this amendment. **Seen before writing it:** sweep D wave 1 on CIFAR
main, development seeds 0-2, validation (her typed summary; `python scripts/analysis/pipeline_0052.py wave1 log/`
records it together with the per-seed table that `sweep_d.py report` prints from log/):
FedHera M2 lr 0.005 -> 25.5 %, 0.01 -> 66.8 %, 0.02 -> 83.7 %; FedHera + PRISM minus FedHera at lr 0.01 +0.40 points;
every FedHera-D arm collapses to 1-2 %; headroom (step H) top +7.2 points, top_iid +22.1 points. No Stage D result has
been seen. This amendment replaces item 4 of the order and amendment 2026-12-23b item 1 (Stage D, safe and held, is on
hold until the pipeline below has recorded its decision); wave 2 of the sections above is not run.

1. **FedHera-D is dropped, as found.** Diagnosis (fixture, real engine, 8 rounds): beta = 0 installs no hook and is
   bit-for-bit FedHera; beta = 1e-9 equals it to 6 digits; the sign is right (the step moves along the server's last
   applied direction); D uses the same lr, tau and rank masks (prefix only, frozen tail untouched). With beta 0.25 /
   0.5 the update norm grows every round (plain about 0.28 flat; beta 0.5: 0.63 -> 2.0) and the cosine to the previous
   direction goes to 0.97 (plain about 0): positive feedback. The direction is the server's previous update, constant
   in the round; AdamW turns a constant gradient bias into lr-sized coherent steps, so the next update aligns with it
   and grows. This is the design (a momentum-like term without decay under an adaptive optimizer), not a coding bug, so
   by Yasmeen's rule it stays out. Its code and configs stay for the record; `fedhera_d_beta` is refused together with
   F1 / F2.
2. **Pipeline (one command per stage, scripts/analysis/pipeline_0052.py; each refuses without the previous record,
   records once in docs/PIPELINE_0052.json, and writes the next submit file).** Scores are validation scores (mean of
   the last 10 rounds); no rule reads a test number.
   - **Stage 0, GPU profile** (`profile-submit`, one job <= 1 h, RTX PRO 6000, QOS rtx6000_unlimited; writes
     log/profile_0052.json): each new candidate against FedHera M2 on CIFAR-100 (3 rounds, 5 clients) and Natural
     Instructions / LLaMA (2 rounds, 2 clients); seconds per round of svd + train + aggregate (rounds >= 1) and the
     CUDA peak allocated memory. **Budgets: time <= 1.10 x, memory <= 1.05 x on both.** Step L refuses unless every
     new candidate passes. `withdraw ARM --reason` drops a failed NEW candidate only (never FedHera, FedHera + PRISM or
     a baseline), only before step L is written, and records its profile numbers, the reason and the date.
   - **Stage 1, step L** (lr tuning): local_lr in {0.01, 0.02, 0.04, 0.08}, seeds 0-2, 100 rounds, on CIFAR main
     (hold-out 5000) and DomainNet main (hold-out 2420, 20 per class); arms FedHera M2, FedHera + PRISM, FlexLoRA,
     HetLoRA, Fed-HeLLo fixed, FedPLoRA and the four candidate families (F1 at mu 0.1, F2, F2 + PRISM, PRISM-simple).
     Rule: per (setting, arm), among lrs with no diverged seed (non-finite loss, collapse, score < 0.05), the best
     pooled score; lrs within 0.5 points tie and the smallest is chosen. **Extension:** while the choice is the
     largest lr run, the next lr (0.16, then 0.32) is run on the same seeds; it stops at the first choice below the
     largest lr (so at divergence) and at 0.32 (flagged EDGE). Existing runs of the same config are reused. Recorded
     in docs/STEP_L_RECORD.json; the record notes that 100-round lrs are used for 500-round Stage D runs.
   - **Stage 2, C1:** every candidate at its tuned lr on CIFAR main, CIFAR k5 (takes main's lrs) and DomainNet main,
     seeds 0-2, with tuned FedHera M2 and FedHera + PRISM. F1 variants (mu 0.01, 1) take the F1 family's lr.
   - **Stage 3, C2:** the best client rule (F1 mu with the largest pooled gain over tuned FedHera) x the best server
     rule (F2, F2 + PRISM, PRISM-simple, FedHera + PRISM), at the F1 family's lr, if both gain (pooled); else not run.
   - **Stage 4, dev decision:** winner = the largest pooled gain over tuned FedHera M2 (9 pairs: 3 settings x 3 seeds)
     among candidates that gain on every setting, have no collapse and meet the budgets (FedHera + PRISM at its tuned
     lr is eligible too). Every candidate is reported pooled, per setting, per seed, with the one-sided paired t and
     marks at >= 3 and >= 5 points. Exactly one winner goes on; none: the frozen method stays.
   - **Stage 5-6, wave 2 and confirmation:** the winner and tuned FedHera M2 on fresh seeds 15-19, same three
     settings. **Adopt** if the pooled gain (15 pairs) >= 3.0 points, one-sided paired t p < 0.05, no collapse; else
     **adopt with the target recorded as not met** if >= 1.0 point with p < 0.05 and no collapse; else the frozen
     method (the B4 winner) stays. Never re-selected on seeds 15-19. Mirrored into docs/B4_RECORD.json
     ('pipeline_0052'; the frozen hashes are untouched).
   - **Stage 7, LEDGAR / NI / Dolly:** {0.5, 1, 2} x the a-priori lr (LEDGAR 0.0005, NI / Dolly 0.0003) for the Stage D
     method and FedHera M2, main setting, seeds 0-2, LEDGAR 100 of 500 rounds and NI / Dolly their 25 rounds, on a
     uniform validation hold-out of the training set (LEDGAR 1000 rows, NI / Dolly 200; FedHera engine); same rule,
     divergence = non-finite loss; an edge choice is flagged, not extended.
   - **Stage 8, Stage D:** docs/STAGE_D.md amendment 2026-12-24c.
3. **Candidates (every one tried is listed here; nothing else is added after a result):** F1 `fedhera_m2_fcurv001`,
   `fedhera_m2_fcurv01`, `fedhera_m2_fcurv1` (client: mu / 2 sum F_g (Delta)^2, mu 0.01 / 0.1 / 1); F2
   `fedhera_fisheragg_m2` (server: per-coordinate merge with weights n_i F_i, normalised so FedHera's weight mass is
   kept); F2 + PRISM `fedhera_fisheragg_prismagg_m2` (PRISM shrinkage on the Fisher-weighted rows); PRISM-simple
   `fedhera_prismsimple_m2` (PRISM mean + James-Stein shrinkage only: no Kalman, no gate); the combination
   `fedhera_combo_m2` (C2). Definitions: utils/fisher.py, scripts/analysis/cand_0052.py. Fisher factors: outer(E[g^2],
   E[a^2]) per LoRA-adapted module from the last local epoch, backward / forward hooks, fp32 in place on the device,
   normalised to mean 1, fp16 upload (MB logged), no per-sample gradients. mu = 0, F constant: bit-for-bit FedHera
   (tests/test_cp10d_0052.py).
4. **Unchanged:** the CP-10 / B4 records, docs/STAGE_D.md's run set and statistics, the original Fed-HeLLo code and
   configs. RTX PRO 6000 packs 3 runs per job (scripts/sbatch/aoraki_gpu_nodes.conf MAX_PACK 3); L40S stays 2.
