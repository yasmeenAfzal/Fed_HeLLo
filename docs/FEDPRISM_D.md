# FedPRISM-D: drift-corrected local steps (DESIGN ONLY, CP-10d 0008 C)

> **Superseded in part (CP-10d 0016).** The implemented FedPRISM-D follows Yasmeen's 2026-12-14 specification:
> download only, the server direction is the update the server last applied per layer (not a phase-1 gradient
> upload as in section 2 below), and the success criterion is the one in docs/PRISM.md "FedPRISM-D (0016)".
> Sections 3 (unbiasedness discussion), 5 (SCAFFOLD) and the no-guarantee statement still apply.

Status: a proposal for review. Nothing here is implemented. It is implemented only after approval, and the
choices marked "pre-registered" are fixed before any run.

## 1. Idea
FedPRISM changes the server side (allocation, estimator, temporal stage). The local-epoch sweep (0008 B) measures
how far each client's LoRA update moves from what an all-layer oracle would do (client drift) and how far the
applied update is from the oracle aggregate (global drift). FedPRISM-D acts on the client side: each local step
mixes the client's stochastic gradient with a server direction m, as in Mime-Lite (Karimireddy et al., 2020):

    d = (1 - beta) g + beta m_l          (per LoRA layer l the client trains)
    theta <- theta - lr * AdamW-step(d)  (the optimiser state is updated with d instead of g)

m_l is fixed during the local round. beta = 0 is exactly the current client.

## 2. What m_l is, given cos(z_t, z_t-1) of about 0
Mime-Lite uses server momentum built from past rounds. Our diagnosis (docs/PRISM.md, CP-10d findings) shows that
consecutive aggregated updates are almost orthogonal: the median cos(z_t, z_t-1) is 0.01 to 0.07. A momentum of
past updates would therefore point in a stale, nearly orthogonal direction; that is the same component that the
Kalman stage injected and that is suspected of doing nothing useful. So m_l is NOT a momentum of past updates.

(CP-10d 0010: the chosen variant is S2, so step 2 below uses S1 shrinkage where the S2 gate is closed and the
unshrunk G_l where it is open.)

Definition (pre-registered): m_l is a current-round estimate of the mean full-batch gradient at the round's start
point x_t, built with the estimator chosen in section 3 (select_cp10.py):
1. Phase 1 (start of round t): each selected client i computes its full-batch LoRA gradient c_il = grad f_i(x_t)
   for every layer l it will train (one forward/backward pass over its data, no step), and uploads it.
2. The server forms, per layer, the chosen estimator on the c_il instead of on the update deltas:
   - estimator weights w_i over the contributors C_l (the PRISM adaptive blend of Eq. 3 and Hajek, with the same
     inclusion probabilities pi_il as the update aggregation);
   - if the chosen variant is S1 (or S2 with a closed gate), the same within-round shrinkage factor
     s_l = max(0, 1 - v_l / ||G_l||^2), v_l = pooled_dispersion(c) * sum w_i^2, G_l = sum_i w_i c_il;
   - if the chosen variant is nokalman or nokalman_step055, no shrinkage (step055 scales the server step, not m);
   - if the chosen variant is kalman_v1 or S2 with an open gate: m_l = G_l (the Kalman state is a filter of
     updates across rounds and has no meaning for a same-round gradient; this is stated, not hidden).
   m_l = s_l G_l, sent back to the clients (downlink + one LoRA-sized vector per trained layer).
3. Phase 2: local training with d = (1 - beta) g + beta m_l.
Why this choice: m_l is evaluated at the current point, so the cos of about 0 between rounds does not make it
stale; the shrinkage protects against the noise of a small |C_l| (budget_3_6_12) in the same way as S1.
Cost: one extra pass over the local data per client per round (no step), +1 LoRA-sized upload (c_i) and +1
LoRA-sized download (m) per client per round, and one extra communication phase per round.

## 3. Unbiasedness under inclusion probabilities
Let client i train layer l with probability pi_il > 0 (PRISM allocation with epsilon exploration), independently
of its data, and let omega_i be its weight in the selected set S_t. The Horvitz-Thompson form
G_l^HT = sum_{i in C_l} (omega_i / pi_il) c_il satisfies E_alloc[G_l^HT] = sum_{i in S_t} omega_i c_il, the
weighted mean gradient of the selected clients at x_t; with uniform client sampling it is unbiased for the
population mean gradient of layer l. The Hajek and Eq. 3 forms used by the adaptive blend are ratio estimators:
biased in general, consistent, with lower variance; the blend weight lambda trades the two as in section 1.4.
The shrinkage s_l < 1 makes m_l biased towards 0 by construction (James-Stein trades bias for variance).
For the local step: given m_l, E[d] = (1 - beta) grad f_i + beta m_l, so the client-specific part
grad f_i - grad F is scaled by (1 - beta). This is the mechanism of Mime-Lite. Status: heuristic. Mime's
convergence analysis assumes an unbiased, full-precision server statistic and full-parameter updates; it does not
cover shrinkage, LoRA factor-space updates, layer-subset training or AdamW, so no guarantee is claimed.

## 4. beta (pre-registered selection on val)
Grid beta in {0, 0.25, 0.5, 0.75, 0.9}. Chosen at E = 5, main setting, seed 0, by the mean val accuracy of the last
10 rounds; ties within 0.001 go to the smaller beta. beta = 0 is in the grid, so "no correction" can win.

## 5. Ablation: SCAFFOLD with HT-weighted server control
Client control c_i (per trained layer, kept by the client between participations), server control c. Local step:
g - c_i + c. After training, c_i+ = c_i - c + (x_t - y_i) / (K lr) (option II of SCAFFOLD). Server:
c <- c + (1/N) sum_{i in C_l} (1 / pi_il) (c_i+ - c_i) per layer (HT weighting for layer inclusion; N clients).
Upload is 2x (update + control delta). Caveat: with 10 of 100 clients per round, a client's c_i is on average 10
rounds old when used again; this staleness is reported, not corrected.

## 6. Pre-registered success criterion (E = 5)
Main setting, E = 5, the chosen beta, seeds 1, 2, 3 (seed 0 was used to choose beta), the same GPU type per seed for
both arms. FedPRISM-D succeeds only if BOTH hold, paired by seed, on the mean over the 3 seeds:
1. global_drift.one_minus_cos (mean over rounds 0 to 99, drift.jsonl) is lower than fedhello's;
2. the mean val accuracy of the last 10 rounds is higher than fedhello's.
Test accuracy is reported after this decision and not used for it. The same comparison is reported against the
chosen FedPRISM without -D, as a secondary result. Failure is reported as failure.

## 7. Implementation outline (after approval)
- Client side: a subclass of LocalUpdateExactFreeze (the protected LocalUpdate is not changed) that receives m and
  beta and replaces p.grad by (1 - beta) p.grad + beta m before optimizer.step(); phase-1 gradient pass in the
  engine; flags `prism_d_beta` (default 0 = off), `prism_d_mode` (mime | scaffold).
- Server side: the chosen estimator applied to the c_il (reuses PrismLayerState with a separate state object, so
  the update statistics are not mixed with the gradient statistics).
- Byte accounting: the extra upload/download is logged in rounds.jsonl.
- Tests: beta = 0 equals the current engine bit for bit; HT unbiasedness of G_l^HT by Monte Carlo over the
  allocation on a synthetic problem; SCAFFOLD control update on a toy quadratic.
