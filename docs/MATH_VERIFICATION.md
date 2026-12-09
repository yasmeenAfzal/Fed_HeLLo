# MATH_VERIFICATION.md — CP-M (maths verification gate), spec revision 10.1

Scope: an independent re-derivation of every equation in PART 1 of the FedPRISM spec (revision 10.1, `docs/FEDPRISM_SPEC.md`), plus the numerical checks in `analysis/verify_math.py`. No repository code was changed.

Reproduce (CPU, about 135–150 s, numpy 2.x and scipy 1.x; under the 5-minute login-node limit):

```
python -I analysis/verify_math.py --seed 0      # exit code 0 iff all checks pass
```

Logs quoted below: `logs/verify_math_seed0.txt`. Seeds 1 and 2 (`logs/verify_math_seed1.txt`, `logs/verify_math_seed2.txt`) also give 15/15 PASS.

Status labels follow §1.6 exactly: **[proved under …]**, **[first-order approximation]**, **[empirical only]**. Convergence of the full algorithm is **not claimed** anywhere.

## 0. Summary

| # | Check | Result | Key number (seed 0) |
|---|---|---|---|
| 1 | HT conditional unbiasedness | PASS* | max layer rel. error 0.0017 at 200,000 draws (pred. s.e. 0.0020); 0.0101 at the spec's 20,000 draws |
| 2 | lambda* is the minimiser (rev. 8 guard) | PASS | closed form never above the 1e-4 grid minimum and never above min(MSE(0), MSE(1)), over 2,000 cases |
| 3 | b_hat noise correction unbiased (true sigma2) | PASS | rel. error 0.0015 |
| 4 | Unbiased dispersion estimator | PASS | max rel. error 0.0006 |
| 5 | Water-filling vs SLSQP | PASS | max rel. objective gap 1.1e-10; KKT certificate holds on 200/200 |
| 6 | Systematic PPS | PASS | 0 bad draws; max \|freq − pi\| 0.0046 |
| 7 | Exact pi of `np.random.choice(replace=False, p)` | PASS | max \|MC − DP\| 0.0040 (l up to 20) |
| 8 | Kalman steady state vs Riccati (true Q) | PASS | max rel. error 0.0045 |
| 9 | Corrected vs old lambda | PASS | samples example 0.2186 vs 0.8415 (old is +6.8% MSE); uniform weights identical (2.6e-14) |
| 10 | Factor mode (Fed-PLoRA), a–d | PASS | Eq. 3 TV 0.258 / 0.232 / 0.227; Hajek 0.435 / 0.060 / 0.025 |
| 11 | b_hat under heterogeneity, pooled vs per_tier | PASS | homogeneous 0.0002; with tier means, pooled −0.213 and per_tier +0.003 |
| 12 | Adaptive Q, new vs old (rev. 8 criterion) | PASS | worst case (d = 1, Q = 2, R = 1) is new +5.0% vs old +4.4%, within +2 pp; max new excess 52.1% (≤ 60%) |
| 13 | Scale invariance ×1e-3 (rev. 8 relative guard) | PASS | lambda 6.5e-15, update 7.4e-13 (the rev. 7 fixed guard gives 2.2e-3) |
| 14 | Closed loop, frozen CP-7 setup, plus 2×2 | PASS | per_tier default (rev. 10.1): A+K over Eq. 3 38.2% at shift 0 (≥ 15%), 41.1% at shift 1 (≥ 30%); pooled ablation 38.2% / 38.4% |
| 15 | Diagnostic: oracle-λ and per_tier, shift 1 (rev. 8) | PASS (diagnostic, no threshold) | see §1.15 |

\* Check 1 runs at 200,000 draws, as the revision-8 spec now states (D1).

The revision-8 decisions are applied: the relative lambda* guard, the Q-check criterion, the frozen closed-loop setup with the tier-correlated variant, D1, F4, F5, the reworded F6, and the oracle-λ / per_tier diagnostic. Seeds 0, 1 and 2 all give 15/15 PASS (exit code 0).

## 1. Derivations, item by item

### 1.1 Target and HT (§1.3) — agrees

Fix S_t. Under A1, delta_ij (masked) = delta_ij^full, a constant given S_t. Under A2, m_ij ~ Bernoulli(pi_ij) marginally, with pi_ij known.

E[AHT_j | S_t] = sum_i omega_i delta_ij E[m_ij]/pi_ij = sum_i omega_i delta_ij = T_j^t.

Only the marginal pi_ij is used, so it holds for any fixed-size within-client design (systematic PPS, successive sampling) as long as clients are independent. **P2 [proved under A1–A2].**

Variance (used by Component B): the clients are independent, so the covariance across clients is zero, and Var(m_ij/pi_ij) = (1 − pi_ij)/pi_ij. In trace form:

Var(AHT_j | S_t) = sum_i omega_i^2 ||delta_ij||^2 (1 − pi_ij)/pi_ij. **Agrees.**

**Check 1.** Setup: 10 clients, RoC 6:3:1 budgets 3/6/12 of l = 12 layers, d = 64, water-filled pi with eps = 0.05, per-client systematic PPS, and fixed deltas. Results: rel. error 0.0017 (uniform omega) and 0.0026 (samples omega) at 200,000 draws. Negative control: Eq. 3 in the same draws is off by 0.26, so the test has power.

**D1 (adopted in the revision-8 spec).** At the spec's 20,000 draws, the Monte Carlo standard error predicted from the exact variance formula above is already 0.6% to 1.1% for layers whose pi sits at the eps floor, because (1 − pi)/pi = 19 there. With 20,000 draws, the 1% bound therefore tests sampling noise, not bias. The first version of this check, with deliberately mismatched scores, failed at 1.49% against a predicted s.e. of 1.07%. The final version gives 1.01% at 20,000 draws against a predicted s.e. of 0.61%. I set the pass criterion at 200,000 draws (s.e. about 0.2%), vectorised so it still runs in about 5 s, and I report the 20,000-draw figure next to it.

### 1.2 Eq. 3 and Hajek (§1.3) — agrees

w3_i = omega_i / sum_{k in C_j} omega_k: the repo's `average_lora_depthfl` under uniform omega (CP-0 will confirm this in code).

wh_i = (omega_i/pi_ij) / sum_{k in C_j}(omega_k/pi_kj). The ratio of two HT totals: the numerator is unbiased for T_j and the denominator for sum omega = 1. By the delta method, the bias is O(1/E|C_j|) and the estimator is consistent as s grows. **[first-order approximation] for the bias order; consistency [proved].** Check 10(d) confirms that the ratio bias shrinks with s: 0.435 → 0.060 → 0.025.

### 1.3 P1 (budget bias and layer-wise inconsistency) — agrees

Write E[A3_j | S_t] = E[N/D] with N = sum_i omega_i m_ij delta_ij and D = sum_i omega_i m_ij. To first order, E[N/D] ≈ E[N]/E[D] = sum_i omega_i pi_ij mu_ij / sum_i omega_i pi_ij. **[first-order approximation].** This is budget bias when pi_ij varies with i, and layer-wise inconsistency when the profile pi_.j varies with j.

Note for Fed-HeLLo (GD-HLA): pi_ij is NOT `layer_prob`. It is the successive-sampling inclusion probability of `np.random.choice(range(l), size=c_i, replace=False, p=layer_prob)` (`algorithms/engine/ffm_fedavg_depthffm_fim.py:177`, public repo commit `c9cdb5e`). This is a nonlinear function of c_i, so the normalised profile pi_.j/c_i differs by tier. That nonlinearity is the source of layer-wise inconsistency in Fed-HeLLo, even with one shared `layer_prob`. Check 7 shows that the bitmask DP gives these pi exactly (max |MC − DP| 0.004 at l = 20).

### 1.4 Component D: lambda* (§1.4) — agrees

Write d_i = wh_i − w3_i. The blend's weights are w3 + lambda·d. The bias part of the blend is (1 − lambda) times the bias of A3, because AH is treated as unbiased. The noise part is the sum of independent eps_i with E||eps||^2 = sigma2. So

MSE(lambda) = (1 − lambda)^2 b + sigma2 (sum w3^2 + 2 lambda sum w3 d + lambda^2 sum d^2).

dMSE/dlambda = −2(1 − lambda) b + 2 sigma2 (sum w3 d + lambda sum d^2) = 0

⇒ lambda (b + sigma2 sum d^2) = b − sigma2 sum w3 d = b + sigma2 (sum w3^2 − sum w3 wh).

This is the spec's formula. The second derivative 2(b + sigma2 sum d^2) ≥ 0, so the problem is convex and clipping to [0, 1] gives the constrained minimiser. **P4 [proved under A3 with true b and sigma2; empirical with estimates].**

Under uniform omega, w3_i = 1/|C|, so sum w3^2 − sum w3 wh = 1/|C| − (1/|C|) sum wh = 0, and lambda* = b/(b + sigma2 sum d^2), the old formula. They coincide exactly when the Eq. 3 weights are equal. **Agrees.**

**Check 2:** 2,000 random cases (lognormal omega, pi ~ U[0.05, 1], b and sigma2 over several decades). The closed form was never above the grid minimum, and never above either endpoint. In these cases the old formula's worst excess MSE was 75.4%. This differs from your 15.5% only because of the case distribution, since mine includes very unequal omega. Both numbers say the same thing: the old formula can be substantially worse.

**Check 9:** n = [500, 100, 50, 20] (--weighting samples), pi = [0.25, 0.5, 0.5, 1], b = 0.01, sigma2 = 0.1 gives lambda* = 0.2186 (MSE 0.06800), against the old b/(b + v) = 0.8415 (MSE 0.07261, +6.8%). Under uniform weighting the two agree to 2.6e-14 over 2,000 cases.

### 1.5 Dispersion estimator (§1.4) — agrees (pooled and per_tier)

Under A3 (common mu_j, i.i.d. eps, E||eps||^2 = sigma2), E sum_{i in C} ||delta_i − delta_bar||^2 = (|C| − 1) sigma2, the standard trace version of the unbiased sample variance. **[proved under A3].** Check 4 gives a max rel. error of 0.0006 for |C| in {2, 3, 5, 10}.

`--prism_sigma per_tier` (rev. 7): with T tiers present and n_t contributors in tier t, E sum_t sum_{i in t} ||delta_i − Abar_t||^2 = sum_t (n_t − 1) sigma2 = (|C| − T) sigma2 under A3, whatever the tier means are. Dividing by |C| − T is therefore unbiased. A singleton tier contributes 0 to the numerator and 0 to the denominator, which is consistent. The fallback to pooled when |C| − T < 1 is needed: with every contributor in its own tier, the numerator is identically 0. **[proved under A3 with tier-level means].** Within-tier client heterogeneity still inflates it (check 11).

### 1.6 Bias estimator b_hat (§1.4) — agrees with the rev. 7 label

AH − A3 = sum_i d_i delta_i. With delta_i = m_i + eps_i (m_i deterministic):

E||AH − A3||^2 = ||sum d_i m_i||^2 + sigma2 sum d_i^2.

So E[||AH − A3||^2 − sigma2 sum d^2] = ||sum d_i m_i||^2 exactly. **[proved].** Check 3 gives a rel. error of 0.0015 with true sigma2.

Two links connect this identity to the b of §1.4, and both are only approximate:
(i) ||sum d_i m_i||^2 = ||E[AH] − E[A3]||^2, which equals b = ||E[A3] − T||^2 only when AH is unbiased. Hajek's ratio bias is large at s = 10 (check 10d: 0.435), so here **[first-order approximation]**.
(ii) The plug-in sigma2_hat. Under A3 as written (common mu_j), b ≡ 0. With client-specific means m_i, the pooled estimate's expectation is sigma2 + sum ||m_i − m_bar||^2/(|C| − 1), so E[b_hat_raw] = b − sum d^2 · spread, which is biased low. Revision 7 labels this "conservative under heterogeneity [empirical]". **Agrees.**

**Check 11** (rev. 7). Setup: 8 contributors (4 / 3 / 1 per tier, pi = 0.25 / 0.5 / 1), uniform omega, d = 32, sigma2 = 2, 200,000 draws.
- Homogeneous means: b = 0, so a relative bias is undefined. I report E[raw b_hat] divided by the noise term sigma2·sum d^2 it corrects: 0.0002 (< 0.02). The max(·, 0) clip then adds +0.092 of that noise term. This is a small positive bias at b = 0, which is the clip's expected effect.
- Tier means only (scale 0.15): rel. bias raw / clipped is pooled −0.213 / −0.210 and per_tier +0.003 / +0.005. **per_tier removes the bias when heterogeneity is between tiers.**
- Tier means plus client-specific means (sd 0.05): pooled −0.259 / −0.254 and per_tier −0.044 / −0.041. **per_tier reduces the bias but does not remove the within-tier part.** [empirical only]

### 1.7 Component A: importance score (§1.5 A) — agrees (F4 fixed in rev. 8)

The HT variance depends on ||delta_ij||^2, so the right per-layer statistic is the second moment, and s_j = sqrt(EMA(mean u^2)) is the RMS norm. **Agrees.** The lr·K normalisation is a rescaling for EMA stability only and has no optimality role.

Fisher relation. Let g_k be K i.i.d. minibatch gradients with mean g_bar and per-sample covariance Sigma. Then delta ≈ −lr sum_k g_k (first order, ignoring drift within a round), so E||delta||^2 ≈ lr^2 (K^2 ||g_bar||^2 + K tr(Sigma)/B), where B is the batch size. The per-sample empirical Fisher trace is ||g_bar||^2 + tr(Sigma). The revision-8 spec includes the 1/B (F4). **[first-order approximation].** Equality is not claimed; the Spearman correlation is logged.

### 1.8 Component B: water-filling (§1.5 B) — agrees

Minimise sum_j s_j^2/pi_j subject to sum pi_j = c and eps ≤ pi_j ≤ 1. The objective is convex on pi > 0 and the constraints are linear, so KKT is necessary and sufficient. Stationarity: s_j^2/pi_j^2 = mu − alpha_j + beta_j, where alpha_j and beta_j are the lower and upper bound multipliers. For free coordinates this gives pi_j = s_j/sqrt(mu), so pi_j = clip(lambda s_j, eps, 1) with lambda = mu^(−1/2). The sum is continuous and non-decreasing in lambda, so bisection finds lambda. Feasibility requires l·eps ≤ c ≤ l. **P3 [proved; convex problem].**

**Check 5:** 200 instances with l from 4 to 32 and eps in {0.01, 0.05, 0.1}. The max relative objective gap to SLSQP is 1.1e-10, and an explicit KKT certificate (equal s^2/pi^2 on free coordinates, ≤ at eps, ≥ at 1) holds on all 200. Note: SLSQP is unreliable here without rescaling scores to max 1, because objectives reach 1e5 and it stops with "positive directional derivative" while violating the sum constraint by up to 4.4. The script rescales, which does not change the argmin, and restarts SLSQP. The KKT solution was never worse than any feasible SLSQP point. F5 edge cases (rev. 8): scores that are 0 get pi = eps, and all-zero scores give uniform c/l. Both are checked.

### 1.9 Component C: systematic PPS (§1.5 C) — agrees

After a random permutation, the cumulative sums partition [0, c) into intervals of length pi_j ≤ 1. The points u + k (k = 0..c − 1, u ~ U[0, 1)) are spaced 1 apart, so each interval contains at most one point, which gives distinct units. There are exactly c points, so exactly c units are selected. The number of points falling in an interval of length pi_j has expectation pi_j and is in {0, 1}, so P(select j) = pi_j for every permutation. **[proved].** Check 6: 50,000 draws per c; 0 draws without exactly c distinct units; max |freq − pi| 0.0046 (scalar sampler) and 0.0062 (vectorised).

### 1.10 Component E: Kalman (§1.5 E) — agrees (F9 resolved in rev. 8)

The isotropic local-level model in trace form: P is the trace of the state error covariance. Steady state: P_pred = P_f + Q and P_f = P_pred R/(P_pred + R), so P_pred^2 − Q P_pred − Q R = 0, which gives P_pred = (Q + sqrt(Q^2 + 4QR))/2. **P5 [proved under A4 with known Q and R].** The floor K_min, the Q adaptation and the trust region all leave this regime: **[empirical only]**. Check 8 (true Q, K_min = 0, d = 16): max rel. error 0.0045 over three (Q, R) pairs.

R_j = sigma2_hat sum wf_i^2 is the noise variance of the blend under A3. **Agrees.**

Adaptive Q (rev. 7). innov = A − x_prev = (T − x_prev) + noise, where T − x_prev has trace variance P_prev + Q (the random-walk step) and the noise has trace variance R, independent of it. So E||innov||^2 = P_prev + Q + R, and ||innov||^2 − R − P_prev is an unbiased single-round estimate of Q, given P_prev is the true posterior error. Averaging the raw estimates before clamping keeps the EMA unbiased; clamping each sample first biases it upward by E[max(X, f)] − E[X] ≥ 0. **Agrees.** P_prev is the filter's own P, which is exact only when Q is known; that circularity is why P5 with adaptive Q is **[empirical only]**, as rev. 7 says.

**Check 12** (rev. 7). 40,000 steps, K_min = 0, the same noise sequence for both rules, burn-in 1,000 steps. Excess MSE over the Riccati optimum, old → new:

| (Q, R) | d = 1 | d = 16 |
|---|---|---|
| (0.05, 4) | +281.1% → +52.1% | +173.2% → +16.0% |
| (0.5, 4) | +53.7% → +25.0% | +29.7% → +3.4% |
| (2, 1) | **+4.4% → +5.0%** | +1.3% → +0.2% |

Time-averaged Q_hat (new rule): d = 1 gives 0.346 / 0.888 / 2.038, and d = 16 gives 0.095 / 0.542 / 2.006 (true values 0.05 / 0.5 / 2).

Your reference (+283 → +54, +54 → +28, +2 → +3) matches the d = 1 column, so your sketch was scalar. At d = 1 and (Q, R) = (2, 1), the new rule is worse than the old one by 0.4 to 0.6 percentage points on all three seeds; the revision-7 reference shows the same (+2% → +3%). In this regime Q ≫ R and K ≈ 1, so overestimating Q costs almost nothing. **Revision-8 criterion:** new excess ≤ old excess + 2 pp in every regime, and new excess ≤ +60%. It holds at both d = 1 and d = 16 on seeds 0, 1 and 2.

Scale-free initialisation (rev. 7): x = A, P = Q_raw = Q = R at the first round with sigma2_hat. Every quantity is then a homogeneous function of ||delta||^2 of degree 1 (sigma2, b, R, P, Q) or 0 (lambda, K, pi), with one exception: the absolute constants. The relevant ones are the +1e-12 in the lambda* denominator, max(||x||, 1e-12) in the trust region, and the bisection bracket. **Check 13** shows that only the first one matters at ×1e-3. Revision 8 therefore replaced it with a relative guard (section 1.13).

### 1.11 Component F — agrees (definitional, ablation only)

### 1.12 Component G: Fed-PLoRA factor mode (§1.5 G) — agrees (F6 reworded in rev. 8)

(a) Uniform r of R without replacement gives P(unit k) = r/R by symmetry. **[proved].** Check 10(a): max |freq − r/R| 0.0044.

(b) theta + sum wf (theta_i − theta) = sum wf theta_i whenever sum wf = 1. With eq3 weights and uniform omega, this is the plain masked mean. **[proved].** Check 10(b): 4.4e-16.

(c) HT weights (example: 4 contributors, pi = [0.25, 0.25, 0.5, 1]) sum to 2.75 ≠ 1. See F6 for the exact statement. The conclusion (forbid HT in factor mode) stands.

(d) R = 16, r in {4, 8, 16} at RoC 6:3:1, uniform omega, 40,000 draws:

| s | Eq. 3 TV to uniform target | Hajek max rel. error |
|---|---|---|
| 10 | 0.258 | 0.435 |
| 40 | 0.232 | 0.060 |
| 160 | 0.227 | 0.025 |

This matches your reference values (0.257 / 0.233 / 0.227 and 0.43 / 0.063 / 0.029) to Monte Carlo precision. The analytic limit of Eq. 3's TV is 0.5 · (0.6·0.375 + 0.3·0.25 + 0.1·1.5) = 0.225. Per-tier mean weights × s at s = 160: Eq. 3 gives 0.622 / 1.249 / 2.520 and Hajek gives 0.994 / 1.007 / 1.014. Full table: `logs/verify_math_seed0.txt`.

**At s = 10, Hajek's ratio bias is large: the r = 16 tier gets 1.435× its target weight, and the r = 4 tier gets 0.863×. That is why the adaptive blend, not Hajek alone, is the main arm.**

---

### 1.13 Scale invariance and the lambda* guard (check 13)

Revision-8 rule (§1.4): with num = b + sigma2(sum w3^2 − sum w3 wh) and den = b + sigma2 sum (wh − w3)^2, lambda* = 0 if den ≤ 1e-12 · (b + sigma2 · sum (w3^2 + wh^2)), otherwise clip(num/den, 0, 1). Both sides of the test scale by the same factor, so lambda* is homogeneous of degree 0 in ||delta||^2.

The guard only fires when the two weight vectors coincide to about 1e-6, that is when sum (wh − w3)^2 ≤ 1e-12 · sum (w3^2 + wh^2) with b = 0. Then AH = A3 and the choice of lambda does not matter, so setting it to 0 is harmless. **Agrees; [proved]** (homogeneity is algebraic).

Pipeline: PRISM allocation (A–C, scores u = ||delta||/(lr K), first-observation EMA, median score for unobserved layers), adaptive blend (D), and Kalman (E with K_min 0.2 and trust 2). Setup: 30 clients, 8 per round, 8 layers, d = 24, RoC 6:3:1 budgets 2/4/8, 25 rounds. Identical generator seeds; the second run multiplies every delta by 1e-3.

| Guard in lambda* | pi | lambda | K | applied update / 1e-3 |
|---|---|---|---|---|
| rev. 8 relative (pass criterion) | 4.4e-16 | 6.5e-15 | 3.3e-16 | 7.4e-13 |
| rev. 7 fixed num / (den + 1e-12), for reference | 4.4e-16 | 2.2e-3 | 4.3e-9 | 5.2e-5 |

These are max relative differences. pi, lambda and K are dimensionless and lie in [0, 1], so for them each difference is divided by max(|a|, |b|, 1), because lambda* = 0 exactly under uniform weights shows up as 2e-16 rounding. The trust region's max(||x||, 1e-12) and the bisection bracket stay invariant to 1e-15.

### 1.14 Closed-loop quadratic test (check 14): FROZEN setup for CP-7 (the spec's CP-7 points here)

The original sketch is not available, so this setup is frozen as the CP-7 test (revision-8 decision). **The old reference numbers (Eq. 3 29.3 / 104.7, adaptive+Kalman 21.5 / 57.0) came from a different, unknown setup and are NOT comparable** to anything below. The CP-7 pass thresholds are unchanged: adaptive+Kalman must beat Eq. 3 by ≥ 15% at shift 0 and ≥ 30% at shift 1, and no run may produce NaN or exceed 10× its round-10 distance.

Every parameter (code: `closed_loop` in `analysis/verify_math.py`):

| Parameter | Value |
|---|---|
| Clients N, layers l, dimension per layer d | 100, 12, 20 |
| Clients per round s | 10, uniform without replacement |
| Tiers (RoC 6:3:1) | 60 / 30 / 10 clients, layer budgets c = 3 / 6 / 12 |
| Allocation | `RandomState.choice(12, c, replace=False, p=q)` for all N clients every round, as Fed-HeLLo does; the c = 12 tier trains all layers |
| q | linspace(0.5, 1.5, 12), normalised to sum 1 |
| pi | exact, by the bitmask DP of check 7 |
| RNG | `np.random.RandomState(seed)` for allocation and schedule; `default_rng([seed, 7919, 1400])` for problem and SGD noise |
| Client loss | f_i(theta) = 0.5 ‖theta − theta*_i‖², summed over layers (unit curvature) |
| Client optimum | theta*_i = base + offset_i + z_i, with base ~ N(0, 3²) and z_i ~ N(0, 1) fixed per client |
| Variant `tier_random` (CP-7 test) | offset_i = shift · v_tier(i), with v_tier ~ N(0, 1) drawn independently for each tier |
| Variant `tier_corr` (rev. 8) | offset_i = shift · kappa_tier(i) · v, with one common v ~ N(0, 1) and kappa = 1.0 / 0.5 / 0.0 for c = 3 / 6 / 12 (low budget shifted furthest) |
| Shifts | 0 and 1 (at shift 0 the two variants are identical) |
| Initial model | theta_0 = 0 |
| Local training | 5 SGD steps, lr 0.3, gradient (theta − theta*_i) + N(0, 1) noise per coordinate, allocated layers only |
| Server weights | uniform omega = 1/s; per layer over contributors C_j |
| Aggregation arms | Eq. 3 (lambda = 0), adaptive (§1.4, rev. 8 guard), Hajek (reference only); each with Kalman off or on |
| PRISM settings | beta_agg 0.9, pooled sigma2, first-observation initialisation, K_min 0.2, trust 2.0, rho 0.05, no coasting |
| Rounds | 300 |
| Metric | ‖theta − theta_opt‖², theta_opt = mean of theta*_i over all N (uniform target); mean of the last 50 rounds |
| Seeds | 5 (seed, …, seed + 4); results are mean ± sd over seeds |

#### 2×2 {debias off/on} × {Kalman off/on}, seeds 0–4 (`logs/verify_math_seed0.txt`)

Values are squared distance to the optimum (lower is better), mean ± sd over 5 seeds.

**tier_random, shift 0** (same as tier_corr at shift 0)

| | Kalman off | Kalman on |
|---|---|---|
| Debias off (Eq. 3) | 66.2 ± 1.6 | 40.9 ± 1.5 |
| Debias on (adaptive) | 66.3 ± 1.6 | 40.9 ± 1.4 |

Hajek alone: 76.6 ± 1.7. Gain of A+K over Eq. 3: **38.2%** (threshold 15%).

**tier_random, shift 1**

| | Kalman off | Kalman on |
|---|---|---|
| Debias off (Eq. 3) | 123.6 ± 4.6 | 83.5 ± 6.4 |
| Debias on (adaptive) | 117.3 ± 4.0 | 76.2 ± 5.6 |

Hajek alone: 117.9 ± 3.4. Gain of A+K over Eq. 3: **38.4%** (threshold 30%).

**tier_corr, shift 1** (low-budget clients shifted further)

| | Kalman off | Kalman on |
|---|---|---|
| Debias off (Eq. 3) | 84.2 ± 1.9 | 55.4 ± 2.6 |
| Debias on (adaptive) | 81.9 ± 1.7 | 52.7 ± 2.2 |

Hajek alone: 86.2 ± 1.7. Gain of A+K over Eq. 3: 37.5% (reported; no threshold set).

Seed sets 1–5 and 2–6 give the same picture (`logs/verify_math_seed1.txt`, `logs/verify_math_seed2.txt`): gains of 38.4 / 37.9 / 37.6% and 38.9 / 38.2 / 38.1%.

**Plain reading [empirical only, toy problem]:**
- The Kalman stage provides most of the gain: 38% at shift 0, and 32–36% at shift 1 on top of either aggregation.
- Debiasing adds no gain at shift 0, which is expected because there is no budget bias without offsets. At shift 1 it reduces distance by 5.1% (tier_random) and 2.7% (tier_corr) with Kalman off, and by 8.7% and 4.9% with Kalman on.
- Hajek alone is worse than Eq. 3 at shift 0 (+16%) and in tier_corr (+2.4%). At s = 10 its ratio variance outweighs the bias it removes, which is why the adaptive blend is the main arm.
- The debiasing gain is smaller in tier_corr than in tier_random, even though tier_corr was built to correlate shift with budget. One plausible cause is that b_hat runs low under heterogeneity (check 11), which keeps lambda conservative. I have not tested this. If you want, I can log lambda in this toy at CP-7 to check it.

### 1.15 Oracle-λ / per_tier diagnostic (check 15), revision 8

Question: is the small debiasing gain in §1.14 caused by an estimated λ that is too cautious, or is the room for improvement itself small? Setup: the frozen closed loop at shift 1, both variants, 5 seeds.

Arms:
- Eq. 3;
- adaptive with pooled σ² (the default);
- adaptive with `--prism_sigma per_tier`;
- adaptive with a **hindsight oracle λ**: for each layer and round, the λ in [0, 1] that minimises ‖A(λ) − T_j‖² against the realised conditional target T_j = mean over S_t of the full deltas.

In this toy the loss is separable across layers, so A1 holds exactly and T_j is known. The oracle uses information no real rule has, so it is a ceiling on what any λ rule can reach in this setup, not an achievable method. Each arm runs with Kalman off and on.

Distance values are the squared distance to the optimum (mean of the last 50 of 300 rounds; mean ± sd over seeds 0–4, `logs/verify_math_seed0.txt`). λ is the mean over layer-rounds with |C_j| ≥ 2.

**tier_random, shift 1**

| Arm | Kalman off | λ | Kalman on | λ |
|---|---|---|---|---|
| Eq. 3 | 123.6 ± 4.6 | 0 | 83.5 ± 6.4 | 0 |
| Adaptive (pooled) | 117.3 ± 4.0 | 0.392 | 76.2 ± 5.6 | 0.392 |
| Adaptive (per_tier) | 115.2 ± 3.9 | 0.549 | 73.4 ± 5.4 | 0.549 |
| Adaptive (oracle λ) | 111.1 ± 3.6 | 0.438 | 68.9 ± 5.2 | 0.438 |

**tier_corr, shift 1**

| Arm | Kalman off | λ | Kalman on | λ |
|---|---|---|---|---|
| Eq. 3 | 84.2 ± 1.9 | 0 | 55.4 ± 2.6 | 0 |
| Adaptive (pooled) | 81.9 ± 1.7 | 0.339 | 52.7 ± 2.2 | 0.339 |
| Adaptive (per_tier) | 81.6 ± 1.7 | 0.391 | 52.3 ± 2.1 | 0.391 |
| Adaptive (oracle λ) | 79.2 ± 1.6 | 0.328 | 49.3 ± 2.0 | 0.328 |

Reduction vs Eq. 3 with the same Kalman setting (off / on), for the pooled, per_tier and oracle arms:

| Seeds | tier_random: pooled / per_tier / oracle | tier_corr: pooled / per_tier / oracle |
|---|---|---|
| 0–4 | 5.2 / 6.9 / 10.2% and 8.7 / 12.1 / 17.5% | 2.8 / 3.1 / 6.0% and 4.9 / 5.6 / 11.0% |
| 1–5 | 5.1 / 6.8 / 10.1% and 8.4 / 11.6 / 16.9% | 2.6 / 2.9 / 5.7% and 4.5 / 5.1 / 10.5% |
| 2–6 | 4.7 / 6.3 / 9.5% and 7.9 / 10.9 / 16.0% | 2.4 / 2.7 / 5.2% and 4.2 / 4.8 / 10.1% |

**Reading [empirical only, toy problem]:**
1. **The ceiling is small.** Even the hindsight oracle reduces distance by only 6.0% (tier_corr) to 10.2% (tier_random) with Kalman off, and 11.0% to 17.5% with Kalman on. The estimated λ (pooled) gets about half of that.
2. **Conservative λ does not explain tier_corr.** There, the mean pooled λ (0.339) is already at the oracle's mean (0.328). The remaining gap comes from the oracle adapting λ round by round to the realised noise, which no real rule can do. My earlier guess in the previous reply ("b_hat runs low, so λ is cautious") is **not supported** for tier_corr. In tier_random, pooled λ is somewhat below the oracle (0.392 vs 0.438).
3. **per_tier with the revision-9 rule (O1).** The Kalman R now always uses the pooled σ², and per_tier affects only b_hat and λ*. per_tier now beats pooled with Kalman both off and on: 6.9% vs 5.2% and 12.1% vs 8.7% (tier_random); 3.1% vs 2.8% and 5.6% vs 4.9% (tier_corr). Before O1, when per_tier also set R, the Kalman-on gain was 0.0% (tier_random) and 1.8% (tier_corr). The smaller within-tier σ² had shrunk R, so K grew and the filter smoothed less. per_tier remains an ablation; the default stays pooled.
4. λ is identical with Kalman off and on. This is expected: in this quadratic, θ cancels from both the dispersion and AH − A3, so the λ statistics do not depend on the trajectory.

### 1.16 Revision 10 / 10.1: per_tier is the default for b_hat and λ* (seed-0 run, `logs/verify_math_seed0.txt`)

Reference code: `LayerState(sigma_mode="per_tier")` keeps two EMAs. The pooled EMA is always updated and always feeds the Kalman R. The per_tier EMA is updated only when |C_j| − (tiers present) ≥ 1. b_hat and λ* use the per_tier EMA once it has an observation, and the pooled EMA before that (a fallback). The closed loop pins `--prism_sigma` for every arm.

Closed loop, seeds 0–4: squared distance to the optimum, Kalman off / on.

| Setting | Eq. 3 | adaptive, per_tier (default) | adaptive, pooled (ablation) |
|---|---|---|---|
| shift 0 (both variants) | 66.2 / 40.9 | 66.3 / 41.0 | 66.3 / 40.9 |
| tier_random, shift 1 | 123.6 / 83.5 | 114.7 / 72.8 | 117.3 / 76.2 |
| tier_corr, shift 1 | 84.2 / 55.4 | 81.5 / 52.1 | 81.9 / 52.7 |

- CP-7 thresholds under the default: gain of A+K over Eq. 3 is 38.2% at shift 0 and 41.1% at shift 1 (tier_random). tier_corr at shift 1 gives 38.1%.
- per_tier fell back to the pooled EMA in at most 0.1% of layer-rounds.
- With the 10.1 fallback rule, the per_tier Kalman-on values are 72.8 and 52.1. Revision 10 had quoted 73.4 and 52.3, which used the old fallback that fed the pooled value into the per_tier EMA.
- Check 15 per_tier λ: mean 0.595 (tier_random) and 0.407 (tier_corr). Gains over Eq. 3 with Kalman on: 12.8% and 5.9%. Oracle: 17.5% and 11.0%.
- Pooled rows are unchanged from the earlier runs.
- Check 13's "fixed guard" reference row changed because the pipeline now uses per_tier. The pass criterion, the relative guard, still holds at 6.6e-15.

## 2. Findings

### 2.1 Resolved
- **F1** (b_hat biased low under heterogeneity), revision 7: relabelled as conservative, `--prism_sigma per_tier` added. Check 11.
- **F2** (Q update tracked P + Q), revision 7: P_prev is now subtracted and the clamp comes after the EMA. Check 12.
- **F3** (fixed starting values of 1), revision 7: everything is initialised from its first observation. Check 13.
- **F8** (the fixed +1e-12 broke scale invariance), revision 8: relative guard. Check 13 PASS.
- **F9** ("new Q ≤ old" failed at d = 1, (Q, R) = (2, 1)), revision 8: criterion is now new ≤ old + 2 pp, and ≤ +60%. Check 12 PASS.
- **F10** (closed loop under-specified), revision 8: setup frozen in §1.14; old reference numbers marked not comparable; tier_corr variant and 2×2 added. Check 14 PASS.

### 2.2 Resolved in revision 8 (continued)
- **D1:** the spec's HT check now uses 200,000 draws. Check 1 reports the 20,000-draw value and the predicted s.e. as well.
- **F4:** the spec's Fisher relation now carries the 1/B on the gradient-variance term.
- **F5:** the spec's bisection bracket uses the smallest positive score; zero scores get eps; all-zero scores give uniform c/l. Code and check 5 updated.
- **F6:** the spec's HT factor-mode statement (§1.5 G and CP-M item (c)) now distinguishes value form ((Σw)² on B·A) from delta form (Σw on the first-order update, (Σw)² on dB·dA).

### 2.3 Resolved in revision 9
- **O1:** the Kalman R always uses the pooled σ²; `--prism_sigma per_tier` affects only b_hat and λ* and stays an ablation. Spec §1.4, §1.5 E and §2.4 (checkpoint state) were updated, with a revision-9 changelog entry. Check 15 above is rerun with it.

### 2.4 Info for CP-0
- **F7:** the public Fed-HeLLo engine draws allocations for all N users before sampling S_t (`ffm_fedavg_depthffm_fim.py:136–138, 166–181, 190`), so global RNG use depends on N.

## 3. Deviations from the spec's test design

- **D1 (now in the spec):** check 1 passes on 200,000 draws (predicted s.e. about 0.2%) instead of 20,000. At 20,000 draws the predicted s.e. reaches 0.6% to 1.1% on layers at the eps floor, so the 1% bound mostly tests noise. The 20,000-draw figure is still reported: 0.0101 on seed 0.
- **D2:** check 5 rescales s to max 1 before SLSQP and restarts SLSQP up to 5 times. A KKT certificate is added as an independent second reference.
- **D3:** check 3 tests the identity with the true sigma2. The plug-in effect is covered by check 11.
- **D4:** check 11 "homogeneous means": b = 0, so the "relative bias" is reported relative to the noise term sigma2·sum d^2.
- **D5:** check 12 runs at both d = 1 (which matches your reference) and d = 16, and applies the revision-8 criterion at both.
