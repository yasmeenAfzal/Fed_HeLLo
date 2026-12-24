# Algorithm 1: PRISM (the frozen method `fedhera_prismagg_m2`), as implemented

CP-10d 0043. This document describes the code at commit "CP-10d 0042" (patch 0042 applied). It was written from the
code, not from earlier design documents. Every step carries its code location as `file:function:line`.
`tests/test_algorithm_doc.py` checks that every location exists and lies inside the named function. Section 6
compares the code with the independent V3 numpy reference. Section 8 lists the ablation points that are marked in
the algorithms.

**Method recorded in `docs/B4_RECORD.json`:** winner `fedhera_prismagg_m2`, "FedHera + PRISM (M2 client side)".

**Config:**
- Stage D arm files: `config/experiments/stage_c/<dataset>/<setting>/sc_fedhera_prismagg_m2.yaml` and, for S3,
  `config/experiments/fedprism_cp10/staged_*/cp10_fedhera_prismagg_m2.yaml`.
- The flags that define the method are `method: fedhera`, `fedhera_tiers: native`, `fedhera_agg: prism`,
  `prism_agg: adaptive`, `prism_kalman: true` and `prism_stage2: s2`.
- The files also set `weighting: uniform`. The engine never reads that flag (see 2.6).
- Engine: `algorithms/engine/ffm_fedhera.py`, function `ffm_fedhera`.

**Short form:** FedHera's client side is unchanged: SVD push of the global update, rank water-filling, a frozen tail
with ATW, and the native M2 tiers. The server replaces FedHera's sample-weighted sum by the PRISM per-module
estimator. That estimator is a precision-weighted mean with a positive-part James-Stein shrinkage when the S2 gate is
closed, and a scalar Kalman filter with an adaptive process noise when the gate is open. It works on the dense merged
update ΔW of each module.

---

## 1. Algorithm (LaTeX)

Packages needed: `\usepackage{algorithm}` and `\usepackage{algpseudocode}`. There are four procedures, written in
the order the code runs:
- Algorithm 1 is the server's round loop.
- Algorithm 2 is one client's work in a round (push, local training, upload).
- Algorithm 3 is FedHera's water-filling rank allocation.
- Algorithm 4 is the per-module PRISM server step.

Each step's comment gives its code location. Paths are shortened as E = algorithms/engine/ffm_fedhera.py,
P = utils/prism.py, H = utils/fedhera_port.py and L = algorithms/engine/ffm_prism.py.

**Ablation markers.** A comment "Abl. A1" ... "Abl. A9" marks a step that an ablation arm removes or changes.
Section 8 gives, for each marker, the arm, the config flag, what the step becomes, and whether that arm is in
Stage D. Steps marked "inactive" exist in the code but do nothing in this configuration (section 3.3).

```latex
% ---------------------------------------------------------------------------------------------- Algorithm 1
\begin{algorithm}[t]
\caption{PRISM: FedHera client side (M2 tiers) with the PRISM server estimator (stage S2). One run.}
\label{alg:prism}
\begin{algorithmic}[1]
\Require clients $i=1..N$ with $n_i$ samples and tier $g(i)\in\{0,1,2\}$ (Low, Medium, High); frozen base weights
  $W^0_k$ and classifier head $h^0$; LoRA modules $k=(\ell,\mathrm{q}),(\ell,\mathrm{v})$, $\ell=1..L$, of shape
  $d^k_{\mathrm{out}}\times d^k_{\mathrm{in}}$; LoRA scale $\alpha$; rounds $T$; clients per round $m$; local epochs
  $\tau$; learning rate $\eta$; batch size $b$; seed $\varsigma$
\Statex \textit{Setup}
\State $\Delta W_k\gets 0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$ for every module $k$ \Comment{E:215--216}
\State $h\gets h^0$ (global head, never changed afterwards) \Comment{E:239--240; inactive head aggregation, Abl. A9}
\State tier of each client from the proportions (6/10, 3/10, 1/10 or 1/3 each), in client-id order \Comment{E:198--204}
\State tier targets $(\bar r^{\,\mathrm{main}}_g,\bar r^{\,\mathrm{tot}}_g)\in\{(4,32),(8,48),(16,64)\}$, all-module rank equivalents \Comment{E:217--219; H:96--98; Abl. A2}
\State budgets $\mathcal B_g$: download bytes $2u\,\bar r^{\,\mathrm{tot}}_g\gamma$, step time $1.7{\cdot}10^{-4}u\,\bar r^{\,\mathrm{main}}_g\gamma$ ms, $u=\sum_k(d_{\mathrm{out}}+d_{\mathrm{in}})$, $\gamma=1.1$ \Comment{E:220; H:118--124}
\State one PRISM state $\mathcal S_k$ per module: $\hat\sigma^2=\hat\sigma^2_{\mathrm{tier}}=b=\textsc{None}$, Kalman uninitialised, $\mathcal H=[\,]$, $z^{\mathrm{prev}}=\textsc{None}$ \Comment{E:222--226; P:379--405}
\State ATW statistics $\mathrm{atw}\gets\emptyset$; latest upload $\mathcal F\gets\emptyset$ \Comment{E:227}
\Statex \textit{Rounds}
\For{$t=0,\dots,T-1$} \Comment{E:295}
  \If{$t=0$} $\eta\gets0.99\,\eta$ \EndIf \Comment{E:302--304 (fix\_lr\_decay false: the test t+1\%1==0 is true only at t=0)}
  \State $S_t\gets$ $m$ distinct clients drawn uniformly by $\mathrm{rng}(\varsigma,t,4)$ \Comment{E:308--309; P:36--38}
  \If{$t>0$}
    \State $U_k\,\mathrm{diag}(\sigma_k)\,V_k^\top\gets\mathrm{SVD}(\Delta W_k)$ for every $k$ (re-compression of last round's PRISM output) \Comment{E:310; H:140--145}
  \EndIf
  \ForAll{$i\in S_t$, in the drawn order} \Comment{E:323}
    \State $(\Delta_{i\cdot},\,r^{\mathrm{main}}_{i\cdot},\,F_i)\gets\textsc{ClientRound}(i,t)$ (Algorithm~\ref{alg:client}) \Comment{E:324--418}
    \State $\mathcal F[i]\gets F_i$ (factors of the modules uploaded) \Comment{E:407}
  \EndFor
  \Statex \textit{Server aggregation}
  \State $\omega_i\gets n_i/\sum_{j\in S_t}n_j$ for $i\in S_t$ (sample-size weights; the config's weighting flag is not read) \Comment{E:418; E:432--433}
  \ForAll{modules $k$} \Comment{E:453; Abl. A1, A1m, A1r, A1x replace this loop}
    \State $C_{t,k}\gets\{i\in S_t:\ r^{\mathrm{main}}_{ik}>0\}$ (clients that trained $k$) \Comment{E:454}
    \If{$C_{t,k}=\emptyset$}
      \State $\textsc{PrismStep}(\mathcal S_k,\emptyset)$ (time update only), $\Delta W_k$ unchanged \Comment{E:456--458}
    \Else
      \State $D\gets[\mathrm{vec}(\Delta_{ik})^\top]_{i\in C_{t,k}}$ (float64), $\omega_C\gets[\omega_i]_{i\in C_{t,k}}$ \Comment{E:459--460}
      \State $u_k\gets\textsc{PrismStep}(\mathcal S_k,D,\omega_C,\pi\equiv1,\text{tier}\equiv0)$ (Algorithm~\ref{alg:prismstep}) \Comment{E:461--462}
      \If{$u_k\neq\textsc{None}$} $\Delta W_k\gets\Delta W_k+\mathrm{reshape}(u_k)$ (float32) \EndIf \Comment{E:463--464}
    \EndIf
  \EndFor
  \Statex \textit{ATW statistics for the next round}
  \State $\|\Delta W\|\gets\big(\sum_k\|\Delta W_k\|_F^2\big)^{1/2}$ \Comment{E:472}
  \ForAll{clients $i$ that have ever uploaded} \Comment{E:473; Abl. A8}
    \State $s_i\gets\cos\big(\{\tfrac{\alpha}{r}B_{ik}A_{ik}\}_k,\{\Delta W_k\}_k\big)$ from $\mathcal F[i]$ ($0$ if a norm $\le10^{-6}$); $\hat t_i\gets t$ \Comment{E:474; H:164--175}
  \EndFor
  \Statex \textit{Evaluation}
  \State evaluate the model $W^0_k+\Delta W_k$ for every $k$ (LoRA adapter off) with head $h^0$ \Comment{E:250--257; E:492}
\EndFor
\end{algorithmic}
\end{algorithm}

% ---------------------------------------------------------------------------------------------- Algorithm 2
\begin{algorithm}[t]
\caption{\textsc{ClientRound}$(i,t)$: downlink push, local training and upload of client $i$}
\label{alg:client}
\begin{algorithmic}[1]
\State $g\gets g(i)$; model $\gets$ copy of the base network $W^0$ with head $h$ \Comment{E:324--329}
\If{$t=0$} \Comment{E:333; round 0: no global update yet}
  \State $r_0\gets\min(8,\bar r^{\,\mathrm{tot}}_g)=8$; $r^{\mathrm{tot}}_{ik}=r^{\mathrm{main}}_{ik}=r_0$ for every $k$; $\lambda_i\gets1$ \Comment{E:334--337}
  \State $\mathrm{gen}\gets$ torch generator seeded $\mathrm{rng}(\varsigma,0,6).\mathrm{integers}(2^{31})+i$ \Comment{E:338--339}
  \ForAll{$k$}
    \State $A^0_{ik}\sim\mathcal U(-d_{\mathrm{in}}^{-1/2},d_{\mathrm{in}}^{-1/2})^{r_0\times d_{\mathrm{in}}}$, $B^0_{ik}\gets0^{d_{\mathrm{out}}\times r_0}$ \Comment{E:341; H:260--265}
    \State install $(A^0_{ik},B^0_{ik})$ as a trainable LoRA, scale $\alpha/r_0$ \Comment{E:342; H:212--239}
  \EndFor
\Else
  \State $(r^{\mathrm{tot}}_{i\cdot},r^{\mathrm{main}}_{i\cdot})\gets\textsc{WaterFill}(\{\sigma_k\},\mathcal B_g)$ (Algorithm~\ref{alg:waterfill}) \Comment{E:345; H:127--136}
  \State $(s,\hat t)\gets\mathrm{atw}[i]$ or $(0,-1)$ if absent; $\lambda_i\gets\mathrm{clip}_{[0,1]}\big(1-e^{-(1+s\cdot0.9^{(t-1)-\hat t})\,t/2}\big)$ \Comment{E:346--347; H:156--161; Abl. A8}
  \ForAll{$k$} \Comment{E:348}
    \State $r\gets r^{\mathrm{tot}}_{ik}$, $p\gets r^{\mathrm{main}}_{ik}$
    \If{$r=0$} install a rank-1 zero adapter, no tail; \textbf{continue} \Comment{E:350--353}
    \EndIf
    \State $A^0_{ik}\gets\mathrm{diag}\big(\sqrt{\sigma_{k,1:r}\,r/\alpha}\big)V_{k,1:r}^\top$, $B^0_{ik}\gets U_{k,1:r}\,\mathrm{diag}\big(\sqrt{\sigma_{k,1:r}\,r/\alpha}\big)$, so $\tfrac{\alpha}{r}B^0A^0=U_{1:r}\Sigma_{1:r}V_{1:r}^\top$ \Comment{E:354; H:148--153}
    \State keep $(A^0_{ik},B^0_{ik})$ unscaled as the reference for the upload \Comment{E:355}
    \If{$\lambda_i<0.999$ and $p<r$} rows $p{+}1..r$ of $A^0$ and columns $p{+}1..r$ of $B^0$ installed $\times\sqrt{\lambda_i}$ \EndIf \Comment{E:356--359; Abl. A8}
    \State install: components $1..p$ trainable (rank-1 zero if $p=0$), $p{+}1..r$ frozen tail (forward hook), scale $\alpha/r$, LoRA dropout \Comment{E:360; H:212--239}
  \EndFor
\EndIf
\Statex \textit{Local training}
\State AdamW (lr $\eta$, betas $(0.9,0.999)$, weight decay $0.01$) over the trainable parameters (LoRA prefixes; ViT: also the head copy) \Comment{E:389--390; L:271--275}
\For{$e=1..\tau$} \Comment{L:280}
  \ForAll{mini-batches $\beta$ of size $b$ of client $i$'s data (shuffled)} \Comment{L:284--295}
    \State zero gradients; $\mathcal L\gets$ task loss of the model on $\beta$; backward; optimizer step
  \EndFor
\EndFor
\Statex \textit{Upload}
\State $F_i\gets\{(A_{ik},B_{ik},\alpha/r)\}_k$: trained prefix concatenated with the frozen tail \Comment{E:397; H:241--252}
\ForAll{$k$ with $r^{\mathrm{tot}}_{ik}>0$} \Comment{E:400--402}
  \State $\Delta_{ik}\gets\tfrac{\alpha}{r}\big(B_{ik}A_{ik}-B^0_{ik}A^0_{ik}\big)\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$ (merged dense change; $B^0=0$ at $t=0$) \Comment{E:403--405; H:268--270}
\EndFor
\State head copy discarded (not uploaded) \Comment{E:421--425; inactive head aggregation, Abl. A9}
\State \Return $\Delta_{i\cdot}$, $r^{\mathrm{main}}_{i\cdot}$, $F_i$ \Comment{E:407--418}
\end{algorithmic}
\end{algorithm}

% ---------------------------------------------------------------------------------------------- Algorithm 3
\begin{algorithm}[t]
\caption{\textsc{WaterFill}$(\{\sigma_k\},\mathcal B_g)$: FedHera's greedy rank allocation for a tier (same for every client of the tier)}
\label{alg:waterfill}
\begin{algorithmic}[1]
\State $c^{\mathrm{down}}_k\gets2(d_{\mathrm{out}}+d_{\mathrm{in}})$, $c^{t}_k\gets1.7{\cdot}10^{-4}(d_{\mathrm{out}}+d_{\mathrm{in}})$, $c^{m}_k\gets7(d_{\mathrm{out}}+d_{\mathrm{in}})$ \Comment{H:130--132}
\State $r^{\mathrm{tot}}_k\gets0$; used $\gets0$ \Comment{H:27--28}
\Loop \Comment{H:33--53}
  \State among $k$ with $r^{\mathrm{tot}}_k<\mathrm{len}(\sigma_k)$ and used $+c^{\mathrm{down}}_k\le\lfloor B^{\mathrm{down}}_g\rfloor$: $k^\star\gets\arg\max\sigma^2_{k,r^{\mathrm{tot}}_k+1}/c^{\mathrm{down}}_k$
  \If{no such $k$} \textbf{break} \EndIf
  \State $r^{\mathrm{tot}}_{k^\star}\gets r^{\mathrm{tot}}_{k^\star}+1$; used $\gets$ used $+c^{\mathrm{down}}_{k^\star}$
\EndLoop
\State $r^{\mathrm{main}}_k\gets0$; $T_{\mathrm{left}}\gets T_g$; $M_{\mathrm{left}}\gets M$ \Comment{H:58--59}
\Loop \Comment{H:64--91}
  \State $a\gets\frac{T_g/T_{\mathrm{left}}}{T_g/T_{\mathrm{left}}+M/M_{\mathrm{left}}}$, $b'\gets1-a$
  \State among $k$ with $r^{\mathrm{main}}_k<r^{\mathrm{tot}}_k$, $c^t_k\le T_{\mathrm{left}}$, $c^m_k\le M_{\mathrm{left}}$: $k^\star\gets\arg\max\sigma^2_{k,r^{\mathrm{main}}_k+1}/(a\,c^t_k+b'\,c^m_k)$
  \If{no such $k$} \textbf{break} \EndIf
  \State $r^{\mathrm{main}}_{k^\star}\gets r^{\mathrm{main}}_{k^\star}+1$; $T_{\mathrm{left}}\gets T_{\mathrm{left}}-c^t_{k^\star}$; $M_{\mathrm{left}}\gets M_{\mathrm{left}}-c^m_{k^\star}$
\EndLoop
\State \Return $r^{\mathrm{tot}},r^{\mathrm{main}}$ \Comment{H:135--136; equal costs: global top-$K$ of $\sigma^2$, section 2.3}
\end{algorithmic}
\end{algorithm}

% ---------------------------------------------------------------------------------------------- Algorithm 4
\begin{algorithm}[t]
\caption{\textsc{PrismStep} for one module in round $t$ (stage S2, Kalman on, $\pi\equiv1$)}
\label{alg:prismstep}
\begin{algorithmic}[1]
\Require state $\mathcal S=(\hat\sigma^2,\hat\sigma^2_{\mathrm{tier}},b,x,P,Q,Q^{\mathrm{raw}},\mathit{init},\mathcal H,z^{\mathrm{prev}})$; rows $\delta_c$, $c\in C$; weights $\omega_c$
\If{$|C|=0$} \Comment{P:432--441}
  \If{$\mathit{init}$} $P\gets P+Q$ \EndIf \Comment{P:435--436; coasting x/2 inactive (coast false)}
  \State \Return \textsc{None} ($\Delta W_k$, $\hat\sigma^2$, $b$, $\mathcal H$, $z^{\mathrm{prev}}$ unchanged)
\EndIf
\If{$x\neq\textsc{None}$ and $\dim x\neq\dim\delta$} reset the Kalman state \EndIf \Comment{P:446--447; P:408--412; never here}
\State $w_3\gets\omega/\sum_C\omega$; $w_H\gets(\omega/\pi)/\sum_C(\omega/\pi)=w_3$ \Comment{P:448; P:235--242; Hajek weights inactive}
\If{$|C|\ge2$} \Comment{P:451--465}
  \State $v_t\gets\frac1{|C|-1}\sum_c\|\delta_c-\bar\delta\|^2$ (unweighted mean $\bar\delta$) \Comment{P:452; P:245--249}
  \State $\hat\sigma^2\gets v_t$ if $\textsc{None}$ else $0.9\,\hat\sigma^2+0.1\,v_t$ \Comment{P:452; P:62--64}
  \State $\hat\sigma^2_{\mathrm{tier}}\gets\mathrm{EMA}_{0.9}(\hat\sigma^2_{\mathrm{tier}},\,\text{within-tier dispersion})=\hat\sigma^2$ (one tier) \Comment{P:453--457; P:252--262; per-tier inactive}
  \State $b\gets\mathrm{EMA}_{0.9}\big(b,\max(\|(w_H-w_3)^\top D\|^2-\hat\sigma^2_{\mathrm{tier}}\|w_H-w_3\|^2,0)\big)=0$ \Comment{P:462; P:265--269; bias inactive}
\EndIf
\State $\lambda\gets0$ before the first statistics, else $\lambda^\star(b,\hat\sigma^2_{\mathrm{tier}},w_3,w_H)=0$; $w\gets(1-\lambda)w_3+\lambda w_H=w_3$ \Comment{P:473--481; P:280--286; blend inactive}
\State $z\gets\sum_{c\in C}w_c\,\delta_c$ \Comment{P:482}
\If{$|C|\ge2$} \Comment{P:486--489; P:309--320}
  \State $\kappa\gets\max\big(0,\,1-v_t\sum_cw_c^2/\|z\|^2\big)$ ($\kappa=1$ if $z=0$); $\tilde z\gets\kappa z$
\Else
  \State $\tilde z\gets z$
\EndIf
\State closed-gate output $\tilde z$ \Comment{P:493; Abl. A3}
\If{$z^{\mathrm{prev}}$ exists, same shape, $\|z\|>0$, $\|z^{\mathrm{prev}}\|>0$} \Comment{P:505--509; Abl. A4}
  \State append $\langle z,z^{\mathrm{prev}}\rangle/(\|z\|\|z^{\mathrm{prev}}\|)$ to $\mathcal H$; keep the last 20
\EndIf
\State $z^{\mathrm{prev}}\gets z$ \Comment{P:510}
\State $n\gets|\mathcal H|$; \textit{open} $\gets n\ge5$ and $\bar{\mathcal H}\sqrt n/s_{\mathcal H}>t_{0.95,n-1}$ (if $s_{\mathcal H}=0$: \textit{open} $\gets\bar{\mathcal H}>0$) \Comment{P:511; P:327--344; P:323--324; Abl. A4}
\If{not $\mathit{init}$} \Comment{P:517--530; Abl. A5}
  \If{$\hat\sigma^2\neq\textsc{None}$} \Comment{P:518--522}
    \State $R\gets\hat\sigma^2\sum_cw_c^2$; $x\gets z$ (float32); $P\gets Q\gets Q^{\mathrm{raw}}\gets R$; $\mathit{init}\gets$ true
  \EndIf
  \State \Return $z$ if \textit{open} else $\tilde z$ \Comment{P:524--530}
\EndIf
\State $R\gets\hat\sigma^2\sum_cw_c^2$ (pooled EMA) \Comment{P:531; Abl. A5}
\State $P^-\gets P+Q$; $K\gets\max\big(P^-/(P^-+R),\,0.2\big)$ \Comment{P:295--297}
\State $e\gets z-x$; $x\gets x+K\,e$ \Comment{P:298--299}
\State $Q^{\mathrm{raw}}\gets0.95\,Q^{\mathrm{raw}}+0.05\,(\|e\|^2-R-P)$ (old $P$); $P\gets(1-K)P^-$; $Q\gets\max(Q^{\mathrm{raw}},10^{-3}R)$ \Comment{P:300--302}
\State $\hat x\gets x\cdot\min\big(1,\,2\|z\|/\max(\|x\|,10^{-12})\big)$; store $x$ as float32 \Comment{P:303--304; P:537}
\State \Return $\hat x$ if \textit{open} else $\tilde z$ \Comment{P:541--549; Abl. A4}
\end{algorithmic}
\end{algorithm}
```

---

## 2. Every formula as implemented

### 2.1 Client sampling, learning rate, seeds

**Sampling.** Each round draws $S_t$ = `make_generator(seed, t, 'schedule').choice(N, m, replace=False)`, where the
generator is `np.random.default_rng([seed, t, 4])`.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:305-309` and `utils/prism.py:make_generator:36-38`.
- All Stage D configs set `prism_schedule: private`, so the global NumPy RNG is never used.
- Sampling is uniform without replacement, independent of tier and of $n_i$.

**Learning rate.** Every config has `fix_lr_decay: false`. The code `if t+1 % args.lr_step_size == 0` parses as
`t + (1 % 1) == 0`, which is true only at $t=0$.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:299-304`.
- So $\eta$ is multiplied by `decay_weight` = 0.99 once, before round 0, and then stays constant: for example
  0.01 becomes 0.0099.
- This is the CP-0 4.1 quirk, and every arm shares it.

**Round-0 adapter seed.** `torch.Generator().manual_seed(make_generator(seed, 0, 'fedhera_init').integers(2**31) + i)`,
which uses purpose id 6.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:338-339`.

### 2.2 Downlink: SVD re-compression of the global update (FedHera)

**SVD.** At the start of every round $t>0$, before any client trains, the server takes the full SVD of the dense
update of every module, $\Delta W_k = U_k\,\mathrm{diag}(\sigma_k)\,V_k^\top$ (float32, `full_matrices=False`).
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:310` and `utils/fedhera_port.py:svd_all:140-145`.

**Where the re-compression sits relative to PRISM.** PRISM aggregates in the dense space and produces $\Delta W$
(2.5). The SVD and the truncation to $r^{\mathrm{tot}}$ happen at the start of the NEXT round and only build each
client's starting adapter. The global model that is evaluated and kept is the full dense $\Delta W$; it is never
truncated.

**Push.** For a client $i$ and a module $k$ with $r=r^{\mathrm{tot}}_{ik}>0$:
- $A^0 = \mathrm{diag}(\sqrt{\sigma_{1:r}\,r/\alpha})\,V_{:,1:r}^\top$ (shape $r\times d_{\mathrm{in}}$)
- $B^0 = U_{:,1:r}\,\mathrm{diag}(\sqrt{\sigma_{1:r}\,r/\alpha})$ (shape $d_{\mathrm{out}}\times r$)
- Together these give $\tfrac{\alpha}{r}B^0A^0 = U_{:,1:r}\mathrm{diag}(\sigma_{1:r})V_{:,1:r}^\top$, the rank-$r$
  truncation of $\Delta W_k$.
- Location: `utils/fedhera_port.py:svd_push:148-153`.

**ATW tail scaling.** If $\lambda_i<0.999$ and $r^{\mathrm{main}}_{ik}<r$, rows $r^{\mathrm{main}}{+}1..r$ of $A^0$
and the same columns of $B^0$ are multiplied by $\sqrt{\lambda_i}$ before installation. The tail of the product is
therefore scaled by $\lambda_i$.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:356-359`.

**Installation.**
- The prefix $1..r^{\mathrm{main}}$ is the trainable peft LoRA.
- Components $r^{\mathrm{main}}{+}1..r$ are a frozen tail, added by a forward hook with the same dropout.
- Both use the scale $\alpha/r^{\mathrm{tot}}$.
- If $r^{\mathrm{main}}=0$, the trainable part is a rank-1 zero adapter, which never receives a gradient.
- If $r^{\mathrm{tot}}=0$, the module gets a zero adapter and no tail.
- Location: `utils/fedhera_port.py:PrefixTail.install:212-239` and `algorithms/engine/ffm_fedhera.py:ffm_fedhera:350-353`.

**Starting model of a client.**
- It is $W^0_k + \tfrac{\alpha}{r}B^0A^0$ (with the ATW-scaled tail), not $W^0_k+\Delta W_k$. The network copied for
  each client is `net_glob`, which keeps the base weights and is never updated.
- The head is the global head $h$, which is the initial head (2.8).
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:325-329`.

**Round 0.**
- Every module gets a plain trainable LoRA of rank $r_0=\min(8, \bar r^{\,\mathrm{tot}}_g)=8$, with peft's default
  init: $A\sim\mathcal U(-d_{\mathrm{in}}^{-1/2},d_{\mathrm{in}}^{-1/2})$ and $B=0$.
- The scale is $\alpha/8$.
- $r^{\mathrm{main}}_{ik}=r^{\mathrm{tot}}_{ik}=8$ for every client and every module.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:333-343` and `utils/fedhera_port.py:default_lora_init:260-265`.

### 2.3 Rank allocation (water-filling, FedHera M2 tiers)

**Tier targets (native, M2).** The tier targets $(\bar r^{\,\mathrm{main}}_g,\bar r^{\,\mathrm{tot}}_g)$ are (4, 32),
(8, 48) and (16, 64), in all-module rank equivalents.
- Location: `utils/fedhera_port.py:module:96-98` and `utils/fedhera_port.py:tier_targets:102-115`.
- Under `native`, the layer budgets `heterogeneous_group{0,1,2}_lora` (6/9/12, 3/6/12, 12/18/24) are NOT used.
- The tier of a client comes only from `heterogeneous_group` (the proportions 6/10, 3/10, 1/10 or 1/3 each),
  assigned in client-id order. Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:198-204`.

**Budgets.** Let $u=\sum_k(d^k_{\mathrm{out}}+d^k_{\mathrm{in}})$, with safety $\gamma=1.1$ (the native default,
`algorithms/engine/ffm_fedhera.py:_fh_cfg:71-72`).
- $B^{\mathrm{down}}_g = 2u\,\bar r^{\,\mathrm{tot}}_g\gamma$ bytes
- $T_g = 1.7\cdot10^{-4}\,u\,\bar r^{\,\mathrm{main}}_g\gamma$ ms
- $M = 64000\cdot2^{20}$ bytes
- Location: `utils/fedhera_port.py:tier_budget:118-124`.

**Allocation of $r^{\mathrm{tot}}$.** This is a greedy fill.
- Repeatedly add one column to the module with the largest $\sigma^2_{k,r_k+1}/c^{\mathrm{down}}_k$, where
  $c^{\mathrm{down}}_k=2(d_{\mathrm{out}}+d_{\mathrm{in}})$.
- Stop when no column fits in $\lfloor B^{\mathrm{down}}_g\rfloor$ or $r_k=\min(d_{\mathrm{out}},d_{\mathrm{in}})$.
- Location: `utils/fedhera_port.py:allocate_r_tot_for_client:26-54`.

**Allocation of $r^{\mathrm{main}}$.** This is a second greedy fill, capped by $r^{\mathrm{tot}}$.
- The gain is $\sigma^2_{k,r_k+1}/(a\,c^{t}_k+b\,c^{m}_k)$, with $c^t_k=1.7\cdot10^{-4}(d_{\mathrm{out}}+d_{\mathrm{in}})$
  ms and $c^m_k=7(d_{\mathrm{out}}+d_{\mathrm{in}})$ bytes.
- $a$ and $b$ are the normalised inverse remaining-budget fractions.
- The fill stops when the time or memory budget is used up. The memory budget never binds.
- Location: `utils/fedhera_port.py:allocate_r_main_for_client:57-92` and `utils/fedhera_port.py:allocate:127-136`.

**Equal column costs.** When every module has the same $d_{\mathrm{out}}+d_{\mathrm{in}}$ (ViT-B and BERT-B: 24 modules
of 768×768; OPT-1.3B: 48 of 2048×2048), the fill reduces to a simpler rule.
- $r^{\mathrm{tot}}$ takes the globally largest $\sigma^2$ over all modules.
- $r^{\mathrm{main}}$ takes the largest among those.
- The tiers' sets are therefore nested.
- `tests/test_algorithm_doc.py::test_fedhera_formulas` checks this.

**Columns per client, summed over modules (equal costs).**

| tier | ViT-B / BERT-B $\sum_k r^{\mathrm{tot}}$ / $\sum_k r^{\mathrm{main}}$ | OPT-1.3B (q, v 2048×2048) |
|---|---|---|
| 0 (Low) | 844 / 105 | 1689 / 211 |
| 1 (Medium) | 1267 / 211 | 2534 / 422 |
| 2 (High) | 1689 / 422 | 3379 / 844 |

The ViT/BERT column is checked by `test_stage_d_tier_columns`. The OPT column was computed with the same code. For
LLaMA-1B (NI) the same formula applies with its own q_proj/v_proj shapes; they are not in this sandbox.

**Determinism.** The allocation depends only on $\Delta W$ (the same for every client) and the tier. All clients of a
tier therefore get identical $(r^{\mathrm{tot}},r^{\mathrm{main}})$ in a round. Whether client $i$ trains module $k$
is deterministic given its tier, which is why PRISM receives $\pi\equiv1$.

### 2.4 ATW (adaptive tail weighting)

**Weight.** $\lambda_i = \mathrm{clip}_{[0,1]}\big(1-\exp(-(1+s_i\,0.9^{\,(t-1)-\hat t_i})\cdot t/T_{\mathrm{atw}})\big)$
with $T_{\mathrm{atw}}=2$. A client that has never uploaded uses $(s_i,\hat t_i)=(0,-1)$.
- Location: `utils/fedhera_port.py:atw_lambda:156-161` and `algorithms/engine/ffm_fedhera.py:ffm_fedhera:346-347`.

**Score.** After each aggregation, every client that has ever uploaded gets
$s_i=\cos(\{\tfrac{\alpha}{r}B_{ik}A_{ik}\}_k,\{\Delta W_k\}_k)$ and $\hat t_i=t$. The score uses the client's
latest full product, prefix plus tail, which may be many rounds old. If either norm is $\le10^{-6}$, $s_i=0$.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:471-474` and `utils/fedhera_port.py:atw_score:164-175`.

**Consequence.** Every past uploader is re-stamped every round, so at use $\hat t_i=t-1$ and the decay factor is
always 1. This is FedHera's code as written (docs/FEDHERA_PORT.md item 10).

**When ATW is active.** $\lambda_i\ge0.999$ needs $(1+s_i)\,t/2\ge6.9$. ATW therefore shapes the first 7 rounds
($s_i=1$) to 14 rounds ($s_i=0$), and longer for negative $s_i$. That is most of the 25 rounds on NI/Dolly and a small part of the 500 rounds elsewhere.

### 2.5 Local training and upload

**Local training.**
- AdamW (torch defaults: betas (0.9, 0.999), eps 1e-8, weight decay 0.01), learning rate $\eta$, $\tau=1$ epoch over
  the client's data, batch $b$, through accelerate.
- Every layer is eligible. Under `fix_freeze_match: true` with integer layer budgets, `block_ids_list` covers all
  layers, so no parameter goes to the lr-0 group.
- Only parameters with `requires_grad` change: the LoRA prefix and, for ViT, the classifier (`modules_to_save`).
  The tail is a plain tensor, not a parameter.
- Location: `algorithms/engine/ffm_prism.py:LocalUpdateExactFreeze.lora_tuning:255-306` and
  `algorithms/engine/ffm_fedhera.py:ffm_fedhera:205-206`.

**Upload.** The upload is the change of the merged product of the full factors (prefix plus tail):

$$\Delta_{ik}=\tfrac{\alpha}{r}\big(B_{ik}A_{ik}-B^0_{ik}A^0_{ik}\big)\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}},\qquad r=r^{\mathrm{tot}}_{ik}$$

- It is computed for every module with $r^{\mathrm{tot}}_{ik}>0$.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:397-406`, `utils/fedhera_port.py:PrefixTail.full_factors:241-252`
  and `utils/fedhera_port.py:product:268-270`.

**The subtracted term is the unscaled push.** $B^0A^0$ is the push before ATW scaling
(`algorithms/engine/ffm_fedhera.py:ffm_fedhera:355`). With the frozen tail scaled by $\lambda_i$, the upload is

$$\Delta_{ik}=\tfrac{\alpha}{r}\big(B^{\mathrm{pre}}_{ik}A^{\mathrm{pre}}_{ik}-B^{0,\mathrm{pre}}_{ik}A^{0,\mathrm{pre}}_{ik}\big)\;-\;(1-\lambda_i)\,U_{:,r^{\mathrm{main}}+1:r}\,\mathrm{diag}(\sigma)\,V^\top_{:,r^{\mathrm{main}}+1:r}$$

This is FedHera's code as written (docs/FEDHERA_PORT.md item 9). In round 0, $B^0=0$, so
$\Delta_{ik}=\tfrac{\alpha}{8}B_{ik}A_{ik}$.

**Aggregation space.** Aggregation is on the merged dense product per module. It is not on the LoRA factors A/B and
not on per-rank components.

### 2.6 Weights and contributor sets

**Weights.** $\omega_i=n_i/\sum_{j\in S_t}n_j$, with $n_i$ the client's training-sample count. The weights are based on
sample counts, not uniform.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:418` and `algorithms/engine/ffm_fedhera.py:ffm_fedhera:432-433`.
- The configs say `weighting: uniform`, but `ffm_fedhera` never reads that key (docs/FEDHERA_PORT.md item 8).
  `test_reference_wrapper_mismatches` shows that reading it literally would give a different update.
- Inside PRISM the weights are renormalised over the contributors: $w_c=\omega_c/\sum_{c'\in C_{t,k}}\omega_{c'}=n_c/\sum_{c'\in C_{t,k}}n_{c'}$
  (`utils/prism.py:blend_weights:235-242`).

**Contributor set.** $C_{t,k}=\{i\in S_t: r^{\mathrm{main}}_{ik}>0\}$
(`algorithms/engine/ffm_fedhera.py:ffm_fedhera:454`).
- A client that holds module $k$ only as a frozen tail ($r^{\mathrm{main}}=0$, $r^{\mathrm{tot}}>0$) uploads a
  $\Delta_{ik}$, but it is excluded.
- In round 0, $C_{0,k}=S_t$ for every module.
- With equal costs (2.3), $C_{t,k}$ is the set of selected clients whose tier has module $k$ among its
  $\sum_k r^{\mathrm{main}}$ columns.

**Arguments passed to PRISM.** Each row is $\delta_c=\mathrm{vec}(\Delta_{ck})$ in float64, with $\pi_c=1$ and tier
label 0 for every contributor (`algorithms/engine/ffm_fedhera.py:ffm_fedhera:459-462`).

### 2.7 PRISM server step (per module)

Each module has its own state (`utils/prism.py:PrismLayerState.__init__:379-405`). The fields are:
- $\hat\sigma^2$ (pooled EMA) and $\hat\sigma^2_{\mathrm{tier}}$ (per-tier EMA)
- $b$ (bias EMA)
- the Kalman state $x$ (float32), $P$, $Q$, $Q^{\mathrm{raw}}$ and the flag `kf_init`
- the gate history $\mathcal H$ (at most 20 cosines) and $z^{\mathrm{prev}}$

The step itself is in `utils/prism.py:PrismLayerState.step:420-549`.

1. **$|C|=0$** (`utils/prism.py:PrismLayerState.step:432-441`): if the filter is initialised, $P\gets P+Q$. Nothing is
   applied: `coast` is false, so there is no $0.5x$ step. $\Delta W_k$, $\hat\sigma^2$, $b$, $\mathcal H$ and
   $z^{\mathrm{prev}}$ are unchanged.
2. **Shape change** (`utils/prism.py:PrismLayerState.step:446-447`): the Kalman state is reset. This never happens
   here, because module shapes are fixed.
3. **Weights:** $w_3=\omega/\sum\omega$ and $w_H=(\omega/\pi)/\sum(\omega/\pi)$, so $w_H=w_3$ with $\pi\equiv1$.
4. **Statistics, only when $|C|\ge2$** (`utils/prism.py:PrismLayerState.step:451-465`):
   - $v_t=\frac1{|C|-1}\sum_c\|\delta_c-\bar\delta\|_2^2$, the unbiased trace dispersion (unweighted mean $\bar\delta$)
     (`utils/prism.py:pooled_dispersion:245-249`).
   - $\hat\sigma^2\gets\mathrm{EMA}(\hat\sigma^2,v_t)$ with $\mathrm{EMA}(\mathrm{None},v)=v$ (first observation) and
     otherwise $0.9\,\mathrm{old}+0.1\,v$ (`utils/prism.py:ema:62-64`).
   - **Per-tier versus pooled:** `prism_sigma: per_tier` also keeps
     $\hat\sigma^2_{\mathrm{tier}}=\mathrm{EMA}(\sum_g\sum_{c\in g}\|\delta_c-\bar\delta_g\|^2/(|C|-\#\text{tiers}))$
     (`utils/prism.py:tier_dispersion:252-262`). Every row carries tier label 0, so
     $\hat\sigma^2_{\mathrm{tier}}\equiv\hat\sigma^2$. In effect $\sigma^2$ is pooled over the FedHera tiers.
   - **Bias:** $b\gets\mathrm{EMA}(b,\max(\|(w_H-w_3)^\top D\|^2-\hat\sigma^2_{\mathrm{tier}}\|w_H-w_3\|^2,0))=0$
     (`utils/prism.py:bias_observation:265-269`).
5. **Blend** (adaptive, `utils/prism.py:PrismLayerState.step:473-481`): $\lambda=0$ before the first statistics, else
   $\lambda^\star(b,\hat\sigma^2_{\mathrm{tier}},w_3,w_H)$ (`utils/prism.py:lambda_star:280-286`). With $w_H=w_3$ and
   $b=0$ the denominator is 0, and the relative guard returns $\lambda^\star=0$. The final weights are
   $w=(1-\lambda)w_3+\lambda w_H=w_3$.
6. **Estimate:** $z=\sum_c w_c\delta_c$ (`utils/prism.py:PrismLayerState.step:482`).
7. **Closed-gate fallback, S1 shrinkage** (`utils/prism.py:s1_factor:309-320` and
   `utils/prism.py:PrismLayerState.step:486-493`):
   - When $|C|\ge2$: $\kappa=\max(0,1-v_t\sum_cw_c^2/\|z\|^2)$, with $\kappa=1$ if $z=0$, and $\tilde z=\kappa z$.
   - The variance estimate is the SAME round's $v_t$, not the EMA.
   - When $|C|=1$: $\tilde z=z=\delta_1$.
8. **S2 correlation gate** (`utils/prism.py:PrismLayerState.step:504-512` and `utils/prism.py:s2_gate:327-344`):
   - If $z^{\mathrm{prev}}$ exists, has the same shape and both norms are $>0$, append
     $\cos(z,z^{\mathrm{prev}})=\langle z,z^{\mathrm{prev}}\rangle/(\|z\|\|z^{\mathrm{prev}}\|)$ to $\mathcal H$ and keep
     the last 20.
   - Then $z^{\mathrm{prev}}\gets z$ always, including when $|C|=1$. $z^{\mathrm{prev}}$ is therefore the last round
     with $|C|\ge1$, not necessarily $t-1$.
   - Gate statistic: the one-sided one-sample $t$-test of $H_0:\mathbb E[\cos]\le0$, $t=\bar{\mathcal H}/(s_{\mathcal H}/\sqrt n)$
     with $s_{\mathcal H}$ the sample standard deviation (ddof 1).
   - The gate is open iff $n\ge5$ and $t>t_{0.95,n-1}$.
   - If $s_{\mathcal H}=0$, it is open iff $\bar{\mathcal H}>0$.
   - The critical values come from the 3-decimal table `_T95` for df 4–19 (`utils/prism.py:module:323-324`). With
     window 20 and min_n 5, the table is always used.
   - State: $\mathcal H$ and $z^{\mathrm{prev}}$ per module, kept for the whole run.
9. **First observation, Kalman init** (`utils/prism.py:PrismLayerState.step:517-530`):
   - Before `kf_init`, if $\hat\sigma^2$ exists (from the first round with $|C|\ge2$): $R=\hat\sigma^2\sum_cw_c^2$,
     $x\gets z$ (float32), $P=Q=Q^{\mathrm{raw}}=R$, and `kf_init` is set.
   - The output is $z$ if the gate is open, else $\tilde z$. That applies on the init round too.
   - Before the first $\hat\sigma^2$, the output is the same, with no filter.
   - Here round 0 has $|C|=m\ge2$ on every module, so the filter is initialised in round 0. Its output is $\tilde z$,
     because the gate is still closed (fewer than 5 cosines).
10. **Kalman update** (`utils/prism.py:PrismLayerState.step:531-540` and `utils/prism.py:kalman_update:289-304`):
    - $R=\hat\sigma^2\sum_cw_c^2$, always the pooled EMA.
    - Predict: $P^-=P+Q$.
    - Gain: $K=\max(P^-/(P^-+R),K_{\min})$ with $K_{\min}=0.2$, or $K=1$ if $P^-+R\le0$.
    - Update: $e=z-x$, $x\gets x+Ke$, $P\gets(1-K)P^-$.
    - Adaptive $Q$: $Q^{\mathrm{raw}}\gets(1-\rho)Q^{\mathrm{raw}}+\rho(\|e\|^2-R-P_{\mathrm{old}})$ with $\rho=0.05$, and
      $Q=\max(Q^{\mathrm{raw}},10^{-3}R)$ (the clamp comes after the EMA, and $Q^{\mathrm{raw}}$ keeps the unclamped
      value).
    - Trust clip: $\hat x=x\cdot\min(1,\ \text{trust}\cdot\|z\|/\max(\|x\|,10^{-12}))$ with trust 2.
    - $x$ is stored as float32.
    - The filter runs every round with $|C|\ge1$ after init, whatever the gate does.
11. **Output** (`utils/prism.py:PrismLayerState.step:541-549`): $\hat x$ if the gate is open, else $\tilde z$. The
    engine adds it to $\Delta W_k$ in float32 (`algorithms/engine/ffm_fedhera.py:ffm_fedhera:463-464`).

**$|C|=1$.**
- No statistics are updated ($\hat\sigma^2$ and $b$ keep their values), $\lambda=0$ and $z=\delta_1$.
- There is no shrinkage ($\tilde z=z$).
- The cosine history and $z^{\mathrm{prev}}$ are updated.
- If the filter is initialised, the Kalman step runs with $R=\hat\sigma^2\cdot1$, using the stale $\hat\sigma^2$.
- The output is $\hat x$ if the gate is open, else $\delta_1$.
- If the filter is not initialised, the output is $\delta_1$.

### 2.8 Head

- The classifier head is never aggregated: `aggregate_head` defaults to false, and no Stage D config sets it.
  - The lines `algorithms/engine/ffm_fedhera.py:ffm_fedhera:421-424` and
    `algorithms/engine/ffm_fedhera.py:ffm_fedhera:465-468` never run.
  - The global head stays at its initialisation $h^0$ (`algorithms/engine/ffm_fedhera.py:ffm_fedhera:239-240`), and
    evaluation uses $h^0$ (`algorithms/engine/ffm_fedhera.py:ffm_fedhera:250-257`).
- **ViT** (CIFAR-100, DomainNet): the classifier is in `modules_to_save`. Clients train their copy locally, starting
  from $h^0$ each round, and then discard it.
- **BERT** (LEDGAR): peft without `modules_to_save` freezes the classifier, so it stays at its random init.
- **LLMs:** no key contains `classifier`, and `lm_head` is a frozen base weight.
- Every Stage D arm uses the same head regime (docs/PRISM.md "Head aggregation").

### 2.9 Global update and evaluation

- The global model is $W^0_k+\Delta W_k$ for every LoRA module, with the LoRA adapter's B set to zero in the evaluation
  copy, plus the head $h^0$.
- Location: `algorithms/engine/ffm_fedhera.py:ffm_fedhera:243-257` and `algorithms/engine/ffm_fedhera.py:ffm_fedhera:492`.
- There is no server learning rate and no momentum: $\Delta W_k\gets\Delta W_k+u_k$ exactly. `server_step` is not
  read by this engine. `server_momentum` / `server_lr` (CP-10d 0044) are read only for FedHera's own aggregation
  (ablation A1m, section 8); with `fedhera_agg: prism` a nonzero momentum is refused
  (`algorithms/engine/ffm_fedhera.py:_fh_cfg:74-81`), and the method's configs leave both at 0 / 1.

---

## 3. Hyperparameters in the Stage D configs

The values below were read with mmengine from every `sc_fedhera_prismagg_m2.yaml` and
`cp10_fedhera_prismagg_m2.yaml` file used by Stage D. Keys that the files leave unset take the code defaults shown.

### 3.1 Per dataset

| | CIFAR-100 | DomainNet-121 | LEDGAR | Natural Instructions | Dolly-15k |
|---|---|---|---|---|---|
| model | ViT-B/16 in21k | ViT-B/16 in21k | BERT-base-uncased | LLaMA-1B-dj-refine-150B | OPT-1.3B |
| LoRA r / α / dropout (targets) | 16 / 16 / 0.1 (q, v) | 16 / 16 / 0.1 (q, v) | 16 / 16 / 0.1 (q, v) | 8 / 16 / 0.1 (q_proj, v_proj) | 8 / 16 / 0.1 (q_proj, v_proj) |
| layers $L$ (modules $2L$) | 12 (24) | 12 (24) | 12 (24) | 24 (48) | 24 (48) |
| rounds $T$ | 500 (S3: 100, 100, 500) | 500 | 500 | 25 | 25 |
| clients $N$ / per round $m$ | 100 / 10 (S3 k5: 5) | 100 / 10 | 100 / 10 | 50 / 10 | 50 / 10 |
| batch $b$ | 128 | 32 | 128 | 1 | 1 |
| local lr (after the round-0 decay) | 0.01 (0.0099) | 0.01 (0.0099) | 5e-4 (4.95e-4) | 3e-4 (2.97e-4) | 3e-4 (2.97e-4) |
| tier proportions | 6/10, 3/10, 1/10 (roc631) or 1/3 each (roc111) | same | same | same | same |
| test evaluation | every round | every round | every round | sparse: every 5th + last 10 | sparse |

- LoRA comes from the original `utils/model_utils.model_setup` for ViT/BERT and from `utils/model_ext.LLM_LORA` for the
  LLMs. `ffm_fedhera` calls `stage_c.model(args, {})`, so `prism_lora_r` is never applied.
- $\alpha$ enters through the push scale $\alpha/r^{\mathrm{tot}}$ and the round-0 scale $\alpha/8$. The configured
  LoRA rank $r$ is not used by the native tiers.
- Precision is set by the accelerate config passed at launch (`accelerate_single_gpu.yaml`, not in the repository).

### 3.2 Common to all configs

| key | value | where |
|---|---|---|
| `fedhera_tiers` | native: (r_main, r_tot) = (4, 32), (8, 48), (16, 64) | config; `utils/fedhera_port.py:module:96-98` |
| `fedhera_safety` | 1.1 (default for native) | `algorithms/engine/ffm_fedhera.py:_fh_cfg:71-72` |
| `fedhera_r0` | 8 | default |
| `fedhera_atw`, `fedhera_atw_temperature` | true, 2.0; ATW_BETA 0.9 | defaults; `utils/fedhera_port.py:module:22` |
| budget constants | 2 bytes/elt, 1.7e-4 ms/param, 64000 MB | `utils/fedhera_port.py:module:19-21` |
| `fedhera_agg` | prism | config |
| `prism_agg` | adaptive | config |
| `prism_kalman` | true | config |
| `prism_stage2` | s2 (window 20, min_n 5, alpha 0.05) | config; `utils/prism.py:PrismLayerState.__init__:379-381` |
| `prism_sigma` | per_tier (equals pooled here) | default |
| `prism_beta_agg` (EMA β of σ² and b) | 0.9 | default |
| `prism_kmin` | 0.2 | default |
| `prism_trust` | 2.0 | default |
| `prism_q_rate` (ρ) | 0.05; Q floor 1e-3 R | default; `utils/prism.py:kalman_update:302` |
| `prism_kalman_coast` | false | default |
| `prism_ess_guard` | false | default |
| `aggregate_head` | false | default |
| `weighting` | uniform in the file, **not read** (n-weights used) | config; `algorithms/engine/ffm_fedhera.py:ffm_fedhera:432-433` |
| `prism_schedule` | private | config |
| `tau`, optimizer | 1, AdamW (wd 0.01) | config; `algorithms/engine/ffm_prism.py:LocalUpdateExactFreeze.lora_tuning:271-274` |
| `decay_weight`, `lr_step_size`, `fix_lr_decay` | 0.99, 1, false (one decay at t=0) | config |
| `fix_freeze_match` | true (every layer trainable) | config |
| `prism_eval_isolate_rng` | true (evaluation does not move the RNG) | config |
| seeds | development 0–4; fresh confirmation seeds per block as in docs/STAGE_D.md | docs/STAGE_D.md |

### 3.3 Steps that are inactive in this configuration

The general code has these branches, but they do nothing here.

| step | why it is inactive | code |
|---|---|---|
| π-sampling / inclusion probabilities | no sampling of layers: water-filling is deterministic, so π ≡ 1 is passed | `algorithms/engine/ffm_fedhera.py:ffm_fedhera:461-462` |
| Hájek / HT weights | with π ≡ 1, $w_H=w_3$ | `utils/prism.py:blend_weights:235-242` |
| λ* blend (adaptive mode) | $w_H=w_3$ and $b=0$, so the guard gives λ* = 0 and the weights stay $w_3$ | `utils/prism.py:lambda_star:280-286` |
| bias EMA $b$ | observation $\max(0-0,0)=0$ every round | `utils/prism.py:bias_observation:265-269` |
| per-tier σ² | all rows carry tier 0, so it equals the pooled σ² (and R always uses pooled) | `utils/prism.py:tier_dispersion:252-262` |
| Kalman coasting at $|C|=0$ | `prism_kalman_coast` false | `utils/prism.py:PrismLayerState.step:437-439` |
| ESS guard (S2c) | `prism_ess_guard` false (it is only allowed with s2b) | `utils/prism.py:PrismLayerState.step:478-480` |
| S2b / S2j closed-gate variants | `prism_stage2` is s2, so the closed output is $\kappa z$ | `utils/prism.py:PrismLayerState.step:493-499` |
| head aggregation | `aggregate_head` false | `algorithms/engine/ffm_fedhera.py:ffm_fedhera:465-468` |
| FedHera-D drift-corrected client step (CP-10d 0046, development sweep only) | `fedhera_d_beta` 0: no gradient hook, the client loop is unchanged | `algorithms/engine/ffm_fedhera.py:ffm_fedhera:229-239`, `algorithms/engine/ffm_fedhera.py:ffm_fedhera:377-378` |
| FedHera's own sum $\sum_i\omega_i\Delta_i$ | replaced by PRISM (`fedhera_agg: prism`) | `algorithms/engine/ffm_fedhera.py:ffm_fedhera:447-449` |
| `weighting` flag | not read by the engine | — |
| shape-change reset | module shapes are fixed | `utils/prism.py:PrismLayerState.step:446-447` |
| tier layer budgets (6/9/12 …) | native tiers ignore them | `utils/fedhera_port.py:tier_targets:102-115` |
| ATW decay $0.9^{t-1-\hat t}$ | always 1, because every past uploader is re-stamped each round | `algorithms/engine/ffm_fedhera.py:ffm_fedhera:471-474` |
| memory budget $M$ in water-filling | never binds | `utils/fedhera_port.py:module:21` |

---

## 4. Notation

| symbol | meaning | code name |
|---|---|---|
| $t$, $T$ | round, number of rounds | `t`, `args.round` |
| $N$, $m$, $S_t$ | clients, clients per round, selected set | `num_users`, `num_selected_users`, `selected` |
| $g(i)$ | FedHera tier of client $i$ (0 Low, 1 Medium, 2 High) | `user_groupid_list[i]` |
| $n_i$ | training samples of client $i$ | `n_true[i]` |
| $k=(\ell,\cdot)$ | LoRA module: query/value (q_proj/v_proj) of layer $\ell$ | `keys` |
| $W^0_k$ | frozen pretrained weight | `base_w[k]` |
| $\Delta W_k$ | global dense update of module $k$ ($d_{\mathrm{out}}\times d_{\mathrm{in}}$) | `dense[k]` |
| $U_k,\sigma_k,V_k$ | SVD of $\Delta W_k$ | `usv[k]` |
| $r^{\mathrm{tot}}_{ik}$, $r^{\mathrm{main}}_{ik}$ | pushed rank, trainable prefix rank | `r_tot[k]`, `r_main[k]` |
| $\bar r^{\,\mathrm{main}}_g,\bar r^{\,\mathrm{tot}}_g$ | tier targets (all-module rank equivalents) | `tiers[g]` |
| $\alpha$ | LoRA alpha | `alpha` |
| $A^0,B^0$; $A,B$ | pushed and trained LoRA factors (prefix + tail) | `init[k]`; `fac[k]` |
| $\lambda_i$, $s_i$, $\hat t_i$ | ATW weight, score, stamp | `lam`, `atw_stats[i]` |
| $\Delta_{ik}$, $\delta_c$ | client update of module $k$, flattened row | `d[k]`, `D[c]` |
| $C_{t,k}$ | contributors to module $k$ in round $t$ | `rows` |
| $\omega_i$, $w_c$ | sample weights over $S_t$, renormalised over $C_{t,k}$ | `w`, `w3`/`wf` |
| $\pi_c$ | inclusion probability (≡ 1) | `pi` |
| $z$ | weighted mean update | `A` in `step` |
| $v_t$ | same-round dispersion | `pooled_dispersion(D)` |
| $\hat\sigma^2$, $\hat\sigma^2_{\mathrm{tier}}$, $b$ | EMAs of dispersion (pooled, per-tier) and bias | `sigma2`, `sigma2_tier`, `b` |
| $\kappa$, $\tilde z$ | S1 shrinkage factor, closed-gate output | `shrink`, `closed_out` |
| $\mathcal H$, $z^{\mathrm{prev}}$ | cosine history (≤ 20), previous estimate | `cos_hist`, `prev_z` |
| $x,P,Q,Q^{\mathrm{raw}},R,K$ | Kalman state, variance, process noise (clamped, raw), observation noise, gain | same names |
| $K_{\min}$, trust, $\rho$, $\beta$ | 0.2, 2.0, 0.05, 0.9 | `kmin`, `trust`, `rho`, `beta_agg` |
| $\hat x$ | trust-clipped filter output | `applied` |
| $h^0$ | initial classifier head | `head_state` |

---

## 5. Plain-language summary

Each round, ten clients are drawn at random. The server compresses its current global update of every
attention-projection matrix with an SVD. Each client receives as many of the top singular directions as its device
tier's download budget allows. Of these, it trains only the strongest few (the tier's compute budget); the rest stay
frozen, and early in training they are damped by ATW. Each client returns the change it made to the full matrix
product. For each matrix, the server averages the changes of the clients that actually trained it, weighted by their
data size. It then decides, from a running test on whether successive average updates keep pointing the same way, how
much to trust history:
- When they do (the gate is open), a Kalman filter blends the new average with the running estimate. Its noise levels
  are learned from the spread between clients, and its step is limited to twice the size of the new average.
- When they do not (the gate is closed), the new average is shrunk toward zero in proportion to how noisy it is
  (positive-part James-Stein).

The result is added to the global update, which is applied to the frozen base model for evaluation. The classifier
head is not aggregated.

---

## 6. Check against the V3 numpy reference

**Reference:** `validation/reference_server_step.py`. It was written from docs/PRISM.md only and imports no project
code (numpy and scipy). Its `layer_step` is one module and one round; its `server_step` adds the weighting, layer
grouping and head.

**Test:** `tests/test_algorithm_doc.py`.
- It runs the engine's server branch, the exact source text of
  `algorithms/engine/ffm_fedhera.py:ffm_fedhera:453-464`, which the test asserts is present verbatim.
- The engine uses real `PrismLayerState` objects with the Stage D values; the reference gets the same inputs.
- The scenario is 40 chained rounds, 3 modules and 10 clients per round with unequal $n_i$ and three tiers.
- The 120 module-rounds included $|C|=0$ 16 times and $|C|=1$ 24 times. The gate was open 89 times. The closed-gate S1
  output was used 15 times. The trust clip fired 10 times.

**Result: no mismatch in the per-module step.** Each round's update agrees within float32 storage of $\Delta W$
(rtol 1e-5). $\hat\sigma^2$, $P$ and $Q$ agree within 1e-9 relative, and the cosine histories within 1e-12.
Algorithm 4 above is therefore what the code computes.

**Differences found (listed in full):**

1. **Gate critical value (numerical, tiny).** The code uses `_T95`, the one-sided 95% $t$ quantiles rounded to 3
   decimals. The reference uses `scipy.stats.t.ppf`. The largest gap is 4.6e-4 (df 10: 1.812 against 1.81246); all
   gaps are ≤ 5e-4 (`test_t_table_vs_scipy`). A $t$ statistic inside that band would open the gate in one and not the
   other. This did not happen in the test.
2. **Weights (wrapper).** `server_step` takes ω from `cfg['weighting']`. The Stage D files say `uniform`, but the engine
   always uses $n_i/\sum n$. The reference matches the engine only with `weighting='samples'`. With `'uniform'` the
   updates differ (> 1e-3, `test_reference_wrapper_mismatches`).
3. **Contributor rule (wrapper).** The reference counts a client as a contributor to a layer when the upload contains
   the layer. The engine uploads a $\Delta_{ik}$ for every $r^{\mathrm{tot}}_{ik}>0$ but counts only
   $r^{\mathrm{main}}_{ik}>0$. The reference matches only when it is given the $r^{\mathrm{main}}>0$ uploads; given
   every upload it differs (> 1e-3).
4. **Layer grouping (wrapper).** The reference stacks all keys of block $j$, query and value together, into one vector
   with one state. The engine has one state per module (query and value separate). It matches with
   `layer_keys = {k: [k]}`.
5. **Head (wrapper).** The reference averages `head_keys`; the engine aggregates no head. It matches with
   `head_keys = []`.
6. **Input space (not a mismatch, a scope note).** The V3 test validated the FedPRISM arm's
   `prism_average_lora` on LoRA factor tensors. Here the rows are the merged dense products. The reference is agnostic
   to what the vectors are, and the test above feeds it dense products.
7. **Not covered by V3.** The FedHera client side (SVD push, water-filling, ATW, the upload with the unscaled push) is
   outside the V3 reference. `test_fedhera_formulas` and `test_stage_d_tier_columns` check it against the formulas in
   2.2–2.5. The existing `tests/test_fedhera_port.py` and `tests/test_fedhera_peft_real.py` check it against FedHera's
   upstream logic.

With the mapping in items 2–5 (ω = sample weights, one module per layer, no head, contributors with
$r^{\mathrm{main}}>0$, π = 1), `server_step` reproduces the engine's $\Delta W$ to within 1e-4 over 12 chained rounds.

---

## 7. For the paper: points a reader would otherwise get wrong

- Aggregation is on the dense merged update of each module, not on the LoRA factors. The SVD truncation applies only
  to what clients receive.
- The weights are proportional to sample count, renormalised over the clients that trained the module.
- σ² is pooled over clients of all tiers, and R uses the pooled EMA.
- With π ≡ 1, PRISM's unbiasedness machinery (Hájek/HT weights, λ*, bias EMA) is inactive. The estimator is: weighted
  mean, then S1 shrinkage or the gated Kalman filter.
- The closed-gate output uses the same round's dispersion. The Kalman R uses the EMA.
- The uploaded delta subtracts the unscaled push, so ATW's tail damping enters the update as $-(1-\lambda)\times$ tail.
- The learning rate is $0.99\,\eta$ throughout (one decay at $t=0$).
- The head stays at its initialisation.

---

## 8. Ablation points in the algorithm

Each "Abl. A*n*" marker in Algorithms 1–4 is listed here. For each one the table gives the arm, the config change
from `fedhera_prismagg_m2`, and what the marked step becomes. It also says where that arm runs:
- **Stage D**: pre-registered in `scripts/stage_d/registry.py`, fresh seeds.
- **CP-10 dev**: development runs only (seeds 0–4, validation), never a Stage D claim.
- **Stage D S5**: the opt-in ablation block of amendments 2026-12-23b and 2026-12-23c (CIFAR-100 and DomainNet-121
  main, seeds 10–14 for every S5 arm since 2026-12-23c), checked on the real engine path by tests/test_cp10d_0044.py
  and tests/test_cp10d_0045.py.
- **code only**: the flag exists and works in this engine, but no config runs it with the FedHera client side.

`tests/test_algorithm_doc.py::test_ablation_points` checks each "becomes" formula below on the engine's code path.

| marker | step in the algorithm | arm (config) | config change | the step becomes | where it runs |
|---|---|---|---|---|---|
| **A1** | Alg. 1, server aggregation loop (E:453–464): PRISM is removed | `fedhera_m2` (`sc_fedhera_m2.yaml`, `cp10_fedhera_m2.yaml`) | `fedhera_agg: fedhera` | $\Delta W_k\gets\Delta W_k+\sum_{i\in S_t}\omega_i\Delta_{ik}$, summed over every upload with $r^{\mathrm{tot}}_{ik}>0$, tail-only uploads included. $\omega_i=n_i/\sum_{S_t}n$ is NOT renormalised over the clients that trained $k$, and there is no state, gate or filter (`algorithms/engine/ffm_fedhera.py:ffm_fedhera:447-449`, `algorithms/engine/ffm_fedhera.py:fedhera_server_update:113-117`). Client side identical. | **Stage D**, primary family (P, all 5 datasets, seeds 10–14): the direct "without PRISM" comparison |
| **A1m** | Alg. 1, server aggregation loop: PRISM replaced by FedHera's sum with server momentum ("is PRISM just momentum?") | `fedhera_m2_fedavgm` (m 0.5, lr 1.0), `fedhera_m2_fedavgm_m09` (m 0.9, lr 0.1) | `fedhera_agg: fedhera`, `server_momentum`, `server_lr` | $s_t=\sum_{i\in S_t}\omega_i\Delta_{ik}$ (as A1); $b_{t,k}=m\,b_{t-1,k}+s_{t,k}$ ($b_{0,k}=s_{0,k}$; modules without uploads: $s=0$, $b$ decays and is still applied); $\Delta W_k\gets\Delta W_k+\eta_s b_{t,k}$ (`algorithms/engine/ffm_fedhera.py:fedhera_server_update:118-136`). Client side identical | **Stage D S5** (opt-in, amendment 2026-12-23b): CIFAR-100 / DomainNet-121 main, seeds 10–14 (2026-12-23c) |
| A1r | Alg. 1, server aggregation loop: FedHera's sum, weights renormalised per module | `fedhera_agg_renorm_only` | `fedhera_agg: fedhera`, `fedhera_agg_renorm: true` | $\Delta W_k\gets\Delta W_k+\sum_{i\in U_k}\frac{\omega_i}{\sum_{j\in U_k}\omega_j}\Delta_{ik}$, $U_k=\{i\in S_t: r^{\mathrm{tot}}_{ik}>0\}$ (tail-only uploads kept) (`algorithms/engine/ffm_fedhera.py:fedhera_server_update:118-126`). **Equal to A1 whenever every client uploads every module** ($\sum_{U_k}\omega=1$) | **Stage D S5** (opt-in, amendment 2026-12-23c): CIFAR-100 / DomainNet-121 main, seeds 10–14 |
| A1x | Alg. 1, server aggregation loop: FedHera's sum without tail-only uploads | `fedhera_agg_exclude_only` | `fedhera_agg: fedhera`, `fedhera_agg_exclude_tail: true` | $\Delta W_k\gets\Delta W_k+\sum_{i\in C_{t,k}}\omega_i\Delta_{ik}$, $C_{t,k}=\{i: r^{\mathrm{main}}_{ik}>0\}$, $\omega_i$ over $S_t$ not renormalised (`algorithms/engine/ffm_fedhera.py:fedhera_server_update:118-126`). **Equal to A1 whenever no client has $r^{\mathrm{main}}_{ik}=0<r^{\mathrm{tot}}_{ik}$**. A1r + A1x together = A5′'s mean | **Stage D S5** (opt-in, amendment 2026-12-23c): CIFAR-100 / DomainNet-121 main, seeds 10–14 |
| A1′ | Alg. 4 used on another client side ("PRISM as a plug-in") | `hetlora_prism`, `flexlora_prism` (`make_configs.s4_arm`) | `rankhet_agg: prism` + the same S2 flags on HetLoRA / FlexLoRA | the same `PrismLayerState.step` on HetLoRA's zero-padded factor deltas or FlexLoRA's product deltas, with the baseline's own weights and π ≡ 1 (`algorithms/engine/ffm_rankhet.py:ffm_rankhet:291-301`). The plain arms are `hetlora` (P) and `flexlora` (S2) | **Stage D** S4 (opt-in; CIFAR-100, LEDGAR, DomainNet-121 main; seeds 10–12) |
| **A2** | Alg. 1 setup, tier targets (E:217–219) | `fedhera_prismagg_m1` (`cp10_fedhera_prismagg_m1.yaml`); with A1: `fedhera_m1` | `fedhera_tiers: matched` (safety 1.0) | $\bar r^{\,\mathrm{tot}}_g=L_g\,r/L$ (our per-tier upload spread over all modules, $L_g$ the tier's layer budget) and $\bar r^{\,\mathrm{main}}_g=\bar r^{\,\mathrm{tot}}_g\times$ (1/8, 1/6, 1/4), with $\gamma=1.0$ (`utils/fedhera_port.py:tier_targets:111-115`). Round 0: $r_0=\min(8,\bar r^{\,\mathrm{tot}}_g)$ | `fedhera_m1`: **Stage D** P; `fedhera_prismagg_m1`: CP-10 dev (B1) |
| **A3** | Alg. 4, closed-gate output (P:493) | `fedhera_prismagg_s2b_m1` | `prism_stage2: s2b` (on M1 tiers) | $\tilde z\gets z$: no S1 shrinkage when the gate is closed | CP-10 dev (on M1, i.e. A2 + A3); on M2 see A3 (S5) |
| **A3** (S5) | Alg. 4, closed-gate output (P:493): the method minus S1 shrinkage (leave-one-out) | `fedhera_prismagg_noshrink` | `prism_stage2: s2b` (all else as the method, M2 tiers) | $\tilde z\gets z$ when the gate is closed; open gate, Kalman and init round unchanged | **Stage D S5** (opt-in, amendment 2026-12-23c): CIFAR-100 / DomainNet-121 main, seeds 10–14 |
| A3′ | same | `fedhera_prismagg_s2j_m1` | `prism_stage2: s2j` (on M1) | $\tilde z\gets e_3+\kappa_J(z-e_3)$ with $e_3=w_3^\top D$ (`utils/prism.py:s2j_factor:350-365`). With π ≡ 1, $z=e_3$, so this is **identical to s2b** ($\tilde z=z$) in this method | CP-10 dev (on M1) |
| **A4** | Alg. 4, the S2 gate (P:504–512, 541–549) | `fedhera_prismagg_nogate` (FedPRISM analogue: `fedprism_kalman_v1`) | `prism_stage2` unset (None), Kalman on | no cosine history and no gate: the output is $z$ in the init round and $\hat x$ (the Kalman output) in every later round with $|C|\ge1$ | **Stage D S5** (opt-in, amendment 2026-12-23b): `fedhera_prismagg_nogate`, CIFAR-100 / DomainNet-121 main, seeds 10–14; CP-10 dev with the FedPRISM client side |
| **A5** | Alg. 4, the Kalman filter (P:517–549) | `fedhera_prismagg_s1only` (FedPRISM analogue: `fedprism_s1`) | `prism_kalman: false` + `prism_stage2: s1` | output $\tilde z=\kappa z$ every round ($z$ when $|C|=1$): S1 only, no temporal state | **Stage D S5** (opt-in): `fedhera_prismagg_s1only`; CP-10 dev (FedPRISM client) |
| A5′ | same | `fedhera_prismagg_meanonly` (FedPRISM analogue: `fedprism_nokalman`) | `prism_kalman: false`, `prism_stage2` unset | output $z$ (plain contributor-renormalised weighted mean). It differs from A1 only in the renormalisation over $C_{t,k}$ and the exclusion of tail-only uploads | **Stage D S5** (opt-in): `fedhera_prismagg_meanonly`; CP-10 dev (FedPRISM client) |
| A6 | Alg. 4, ESS guard | (`fedprism_s2c`) | `prism_ess_guard: true` (requires s2b) | λ ← 0 when the Kish ESS of $w_H$ is below 2. λ is already 0 with π ≡ 1, so **no effect here** beyond s2b (A3) | not run with FedHera |
| A7 | Alg. 4, λ*-blend, Hájek weights, bias EMA (P:448, 451–481) | — | `prism_agg: eq3` (λ = 0) or `hajek` (λ = 1) | with π ≡ 1, $w_H=w_3$, so eq3, hajek and adaptive all give $w=w_3$: **no effect** (`ht` gives $w=\omega$ unnormalised over $C$) | not run with FedHera |
| **A8** | Alg. 2, ATW (E:346–347, 284–287) and Alg. 1, ATW scores (E:471–474) | — | `fedhera_atw: false` | $\lambda_i=1$: the tail is installed unscaled, so the upload loses its $-(1-\lambda_i)\times$tail term; no scores are computed | code only (no config) |
| **A9** | Alg. 1 setup / Alg. 2 upload, head (E:421–425, 360–363) | (FedPRISM `*_headagg` settings) | `aggregate_head: true` | each client uploads its head change; after the LoRA aggregation, $h\gets h+\sum_i\frac{n_i}{\sum n}(h_i-h)$ over all uploaders (FedAvg). ViT only (the BERT head is frozen and the LLMs have none) | code only for FedHera + PRISM; CP-10 dev (FedPRISM client, budget_3_6_12 / k5) |

**What the ablations isolate, read from the algorithm:**
- A1 against the method is the only Stage D comparison that removes PRISM on an identical client side. It is the
  primary claim against `fedhera_m2`.
- A1′ tests whether Algorithm 4 transfers to other client sides.
- A3 and A3′ (dev) isolate the closed-gate shrinkage on M1; A3 (S5, 2026-12-23c) removes only the shrinkage from
  the method on M2 (leave-one-out: method minus shrinkage, against A5 = shrinkage alone).
- A5′, A5 and A4 are Stage D block S5 (opt-in, amendment 2026-12-23b), with the method as the reference on the
  same seeds. Mean only → + shrinkage → + Kalman without the gate → the method isolates each part of Algorithm 4.
- A1m (S5) asks whether PRISM is just server momentum: FedHera's own sum with FedAvgM on the dense update, compared
  with the method on the same seeds.
- A1r and A1x (S5, 2026-12-23c) split A5′'s two changes against A1: renormalising the weights over each module's
  uploaders, and leaving out tail-only uploads. Each is a no-op in any run where its condition never arises (every
  client uploads every module; no tail-only upload); rounds.jsonl `ranks_by_tier.modules_trained` shows which.
- A6 and A7 cannot change anything in this method, because π ≡ 1; section 3.3 explains why.
- No ablation of the water-filling or the SVD push exists apart from A2's tier change.
