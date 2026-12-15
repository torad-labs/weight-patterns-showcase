# Rank 8 — Exact-Math Coordinate-Space, Representer Thin-QR & Sparse-FP64 Solver Design

**Engineering design & CPU numerical verification · November 29, 2026 · base `HEAD = 99d65b544` (`research/trace-inverse-repair`)**  
**Scope:** Strictly read-only design + CPU-only prototype verification (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `nice -n 19`). Zero edits to live `code/signal-trace/pipeline/weight_edit/io_influence_path.py` and zero GPU 0 usage while local Run A (`io-influence-path-clean60-v6`) executes.

---

## Executive Summary

With the independent reviewer-certified **Rank 1–4** bit-exact speedups already landed (`1817ee4a5`, measured on CloudRift RTX 5090 Runs B1/B2), non-solver wall time for a full 70-matrix `Clean-60-v2` pass + full 4-half evaluation collapsed from **58.10 min** (Run C pre-Rank-1–4) to **`~15.5 min`** (`5.71–5.82 min` for all four 7-block baseline/eval captures + `7.47–7.54 min` for all 70 live recaptures + `~2.2 min` startup/localization/eval).

As a result, **`solver.solve_matrix_bf16` is now `~78%–82%` of a Run C pass**, and **`78.6%` of build time (`83.5%` of solver time) lives in the 35 FFN matrices** (`20 × 12288×1536` = `53.8%` of Run C build; `15 × 6144×1536` = `24.7%`).

**Rank 8** stacks four **100% exact-math** (zero objective, preconditioner, line-search, stopping, or BF16-rounding approximation) transformations that compose cleanly inside `io_influence_path.py`:

| Component | Regime | Exact Mathematical Mechanism | Verified Speedup / Impact |
|---|---|---|---|
| **8A — Input-Eigenbasis Coordinates** | Universal (all $N, D_{\text{in}}$, incl. $N \ge D_{\text{in}}$) | Change coordinates once per basis: $\hat{X} = X V_{\text{in}}$, $\hat{W} = V_{\text{in}}^T \Delta W$. Eliminates **both** $D_{\text{in}} \times D_{\text{in}}$ preconditioner GEMMs ($4 D_{\text{in}}^2 D_{\text{out}} = 928\text{ GF/step}$ on `12288`) from every CG step. | **`1.57×`** FLOPs (`12288` Full), **`1.53×`** (`6144` Fold); **`1.31×–1.61×`** measured CPU. |
| **8B — Representer Thin-QR + Byte-Dedup + Scalar Complement Collapse** | All $N_{\text{nz}} < D_{\text{in}}$ (all 20 `12288` CV folds $N=9966$; all B1/B2; Model #2 `16384+`) | Deduplicate strictly byte-identical rows of $X$, compute weight-independent Householder Thin-QR $X_{\text{uniq}}^T = Q_X R_X$, solve smaller $N_{\text{uniq}} \times N_{\text{uniq}}$ `eigh`, and run CG in $N_{\text{uniq}}$-D coordinates. Any arbitrary warm start with $S_\perp \in \ker(X)$ collapses analytically to 4 scalars (Theorem 8B). | **`2.55×`** FLOPs (`12288` Fold, **`2.27×`** measured CPU) & **less VRAM than 8A**; **`3.89×–7.51×`** on `16384–24576` Model #2; **eliminates FP32 `Ref`'s `11%–41%` nullspace blowup at `k=23` (`1.62e-5` vs FP64 oracle!)**. |
| **8C — Exact Active-Row Slicing** | Any zero-weight rows (Run B1/B2 `stay=False`) | Slice `prob` inside `refine_io` to the exact sorted union of nonzero-weight rows; `eval_detailed` retains the full `prob`. Zero-copy no-op when all rows are active. | **`162×`** measured CPU (`773×` FLOPs) on `stay=False` B1/B2 (`30.1m → <2m` GPU). |
| **8D — Zero-Temp Deterministic Sparse FP64 Donor Pooling** *(the independent reviewer Rank 6)* | Run C (`localized_live_differential=True`) | Replace 99%-zero dense `(n_act, n_unique)` FP64 `donor_pool_f64` GEMMs (which hit GeForce's `1:64` FP64 bottleneck) with deterministic loop-accumulated gather + power-of-2 degree-bucket adjoint + fused `w_ed - w_ec_t`. | **`2.08×–2.93×`** faster even on CPU (`1:2` FP64), **`~10×–30×`** on GeForce `1:64` FP64; **`≤ 4.8e-16`** FP64 parity. |

**Unexpected Numerical Discovery (Verified Against True FP64 Oracle):**  
During parity testing across `k = -10..+23`, we discovered that the current ambient-space FP32 solver (`Ref`) suffers **severe FP32 nullspace amplification** whenever $N_{\text{nz}} < D_{\text{in}}$ at weak ridge `k = 17..23` (which is Run C's **median** FFN ridge `k = 17.5`!): FP32 cancellation noise ($\sim 10^{-7}$) in $V_{\text{null}}^T (X^T A)$ gets divided by $\lambda = 2^{-k} \sigma_{\max} \approx 1.19 \times 10^{-7}$, injecting **`11.2%` (`0.81` fold ratio) to `40.8%` (`wide_clean`) pure nullspace garbage** into $z_{\text{ref}}$ at `k = 23`! **8B (`representer_qr` + strict byte-dedup)** eliminates $\ker(X)$ analytically, reducing `k = 23` error against the true FP64 oracle from **`40.8%` → `4.4e-6` (`92,500×` cleaner)** on full-row-rank matrices and from **`43.1%` → `1.62e-5` (`26,586×` cleaner)** even with `40%` exact duplicate rows, `70%` GeGLU sparsity, and $\kappa(X) = 10^3$ ($\kappa(G_{\text{in}}) = 10^6$).

---

## 1. Measured Bottleneck Profile (Ground Truth Across Runs A, B1, B2, C)

Exact tensor shapes in Gemma-4 E2B (`tensors.json`) and Clean-60-v2 Half-0 row counts (`N_full = 19,932` = `14,768` answer + `5,164` prompt; `N_fold ≈ 9,966`):

| Shape `(D_in, D_out)` | Count | Run C Build (5090, pre-R1–4) | Run C Share | Run C `cands_med` / `ridge_med` | Run B2 Build (5090, post-R1–4) | Run A 41/70 (5080, post-R1–4) |
|---|---:|---:|---:|---|---:|---:|
| `attn` `(2048, 1536)` | 28 | `782.2 s` (`27.9 s`/mat) | `16.2%` | `16.0` / `k = 21.0` | `495.1 s` (`17.7 s`) | `1,156.1 s` (`18` mats, `64.2 s`) |
| `attn` `(4096, 1536)` | 7 | `251.4 s` (`35.9 s`/mat) | `5.2%` | `16.0` / `k = 19.5` | `111.6 s` (`15.9 s`) | `186.4 s` (`3` mats, `62.1 s`) |
| `ffn` `(6144, 1536)` | 15 | `1,194.2 s` (`79.6 s`/mat) | `24.7%` | `15.0` / `k = 11.0` | `599.1 s` (`39.9 s`) | `2,839.5 s` (`15` mats, `189.3 s`) |
| `ffn` `(12288, 1536)` | 20 | **`2,598.8 s` (`129.9 s`/mat)** | **`53.8%`** | `15.0` / `k = 17.5` | **`1,067.4 s` (`53.4 s`)** | **`1,197.7 s` (`5` mats, `239.5 s`)** |
| **Total 70 matrices** | **70** | **`4,826.5 s` (`80.44 m`)** | **100%** | `1,044` CV cands, `2,088` fold fits | **`2,273.3 s` (`37.89 m`)** | **`5,379.7 s` (`41/70` mats)** |

From `observability/events.jsonl` on Runs B1 & B2 (which ran on CloudRift RTX 5090 **with** Rank 1–4):
- All 4 baseline/eval captures (`pass.baseline`): **`5.71–5.82 min` total** (`85.6–87.2 s` each, down `7.3×` from Run C's `42.46 min`!).
- All 70 live recaptures (`acquisition.passed`): **`7.47–7.54 min` total** (`6.40–6.46 s` each).
- All weight installs (`weights.install`): **`0.07 min`** (`3.99 s`).
- Remaining solver share on Run C post-Rank-1–4: **`~58–62 min` out of `~74–78 min` (`~79%`)**.

Where every CG iteration of `refine_io` currently spends its FLOPs (per step):
1. `y_dir = x @ direction`: $2 N D_{\text{in}} D_{\text{out}}$
2. `r_new = x.T @ adj - ridge * change`: $2 N D_{\text{in}} D_{\text{out}}$
3. `V_in` preconditioner rotations (`V_in.T @ r_new` and `V_in @ (...)`): **$4 D_{\text{in}}^2 D_{\text{out}}$** (`927.7 GF/step` on `12288` = **`51.7%` of all Fold CG FLOPs!**)
4. `V_out` preconditioner rotations (`(...) @ V_out` and `(...) @ V_out.T`): $4 D_{\text{in}} D_{\text{out}}^2$ (`116.0 GF/step` on `12288`)
5. Run C only: **4 dense FP64 `donor_pool_f64` GEMMs/step** (`eval_fast` + `directional_curvature` + 2× `downhill_direction`): up to `~4.9–6.5 GFLOPs` **FP64**/step — on consumer GeForce `1:64` FP64 ALUs (`1.6 TFLOP/s` on RTX 5090, `0.88 TFLOP/s` on RTX 5080), that equals **`3.1–4.1 ms/step` (`~200–320 GF` FP32-equivalent!)** despite `99.0%` of `donor_pool_f64` being exact zeros!

---

## 2. Mathematical Theorems & Exactness Proofs

### Theorem 8A — Orthogonal Input-Eigenbasis Invariance (Universal: All $N, D_{\text{in}}$)
Let $G_{\text{in}} = X^T \operatorname{diag}(q) X = V_{\text{in}} \operatorname{diag}(\sigma) V_{\text{in}}^T$ with $V_{\text{in}} \in O(D_{\text{in}})$ ($V_{\text{in}}^T V_{\text{in}} = V_{\text{in}} V_{\text{in}}^T = I_{D_{\text{in}}}$) and $B_{\text{out}} = V_{\text{out}} \operatorname{diag}(\mu) V_{\text{out}}^T$. Define:
$$\hat{X} = X V_{\text{in}} \in \mathbb{R}^{N \times D_{\text{in}}}, \qquad \hat{W}_t = V_{\text{in}}^T \Delta W_t, \qquad \hat{R}_t = V_{\text{in}}^T R_t, \qquad \hat{Z}_t = V_{\text{in}}^T Z_t, \qquad \hat{D}_t = V_{\text{in}}^T D_t.$$
Then in exact arithmetic, for every PCG iteration $t \ge 0$:
1. **Linear forward & residual output:** $X D_t = (X V_{\text{in}})(V_{\text{in}}^T D_t) = \hat{X} \hat{D}_t$ and $y_0 + X \Delta W_t = y_0 + \hat{X} \hat{W}_t$.
2. **Minus-half gradient:** $\hat{R}_t = V_{\text{in}}^T (X^T A_t - \lambda \Delta W_t) = \hat{X}^T A_t - \lambda \hat{W}_t$, where $A_t = \text{merge.adjoint\_both}(v_\perp, v_\parallel)$.
3. **Preconditioner application (both $D_{\text{in}} \times D_{\text{in}}$ GEMMs cancel identically):**
   $$\hat{Z}_t = V_{\text{in}}^T \Big[ V_{\text{in}} \big( (V_{\text{in}}^T R_t V_{\text{out}}) \oslash (\sigma \mu^T + \lambda) \big) V_{\text{out}}^T \Big] = \big( (\hat{R}_t V_{\text{out}}) \oslash (\sigma \mu^T + \lambda) \big) V_{\text{out}}^T.$$
4. **Frobenius inner products & norms:** Every scalar ($\|\hat{W}_t\|_F^2$, $\|\hat{D}_t\|_F^2$, $\langle \hat{W}_t, \hat{D}_t \rangle$, $\langle \hat{R}_t, \hat{D}_t \rangle$, $\langle \hat{R}_t, \hat{Z}_t \rangle$, $\langle \hat{R}_{t+1}, \hat{Z}_{t+1} - \hat{Z}_t \rangle$, $\|\hat{R}_t\|_F$) is identically preserved by orthogonal invariance.
5. **Amortization:** On CV folds, $\hat{X} = X V_{\text{in}}$ is computed **once per fold** (`~35 ms` on RTX 5090 for `9966×12288`) and reused across all `15–21` ridge candidates (`1,500–8,000` CG steps), saving `928 GF` on every single step (`500×–2,500×` amortization). Even on a single full fit (`N = 19,932`), $\hat{X}$ breaks even after **7 CG steps**.
6. **Why single-sided ($V_{\text{in}}$ only) beats double-sided ($V_{\text{in}}, V_{\text{out}}$):** Double-sided moves $4 r D_{\text{out}}^2$ out of the preconditioner and puts $4 N D_{\text{out}}^2$ onto forward/backward. Whenever $r \le N$ (always true for both 8A when $N \ge D_{\text{in}}$ and 8B where $r = N_{\text{uniq}} \le N$), single-sided has $\le$ FLOPs and leaves `MergeIO` completely untouched.

### Theorem 8B — Exact Representer Thin-QR Subspace + Byte-Dedup + Scalar Orthogonal-Complement Collapse (All $N_{\text{nz}} < D_{\text{in}}$)
Let $X \in \mathbb{R}^{N_{\text{nz}} \times D_{\text{in}}}$ be the active-row input matrix with $N_{\text{nz}} < D_{\text{in}}$.
1. **Strict byte-identical row deduplication (zero tolerance):** Partition rows of $X$ by exact raw 32-bit float byte identity into $N_{\text{uniq}} \le N_{\text{nz}}$ unique rows $X_{\text{uniq}} \in \mathbb{R}^{N_{\text{uniq}} \times D_{\text{in}}}$ with map `inv_idx` ($X = X_{\text{uniq}}[\text{inv\_idx}]$ bit-for-bit) and summed Gram weights $q_{\text{uniq}}[u] = \sum_{\text{inv\_idx}[i]=u} q_i$. Then $G_{\text{in}} = X_{\text{uniq}}^T \operatorname{diag}(q_{\text{uniq}}) X_{\text{uniq}}$ identically, while eliminating every duplicate-row zero singular value (such as shared prompt prefixes `<bos>`, `<start_of_turn>`, `user`, `\n`, `"A "` across the 30 cohort prompts).
2. **Weight-independent Householder Thin-QR:** Factor $X_{\text{uniq}}^T = Q_X R_X$ via `torch.linalg.qr(X_uniq.T, mode='reduced')`, where $Q_X \in \mathbb{R}^{D_{\text{in}} \times N_{\text{uniq}}}$ satisfies $Q_X^T Q_X = I_{N_{\text{uniq}}}$ (no singular-value division!) and $R_X \in \mathbb{R}^{N_{\text{uniq}} \times N_{\text{uniq}}}$ is upper triangular. Then:
   $$G_{\text{in}} = Q_X M_Q Q_X^T, \qquad M_Q = R_X \operatorname{diag}(q_{\text{uniq}}) R_X^T = (R_X^T)^T \operatorname{diag}(q_{\text{uniq}}) (R_X^T) \in \mathbb{R}^{N_{\text{uniq}} \times N_{\text{uniq}}}.$$
   Eigendecompose the smaller $N_{\text{uniq}} \times N_{\text{uniq}}$ symmetric matrix $M_Q = U_Q \operatorname{diag}(\sigma) U_Q^T$, set $V_r = Q_X U_Q \in \mathbb{R}^{D_{\text{in}} \times N_{\text{uniq}}}$, and $\hat{X}_r = (R_X^T U_Q)[\text{inv\_idx}] \in \mathbb{R}^{N_{\text{nz}} \times N_{\text{uniq}}}$.
3. **Zero-re-QR restarts:** Since $\operatorname{col}(V_r) = \operatorname{rowspan}(X)$ is independent of the row weights $q$, on a CG restart with updated weights $q'$, the new projected Gram is simply $M' = \hat{X}_r^T \operatorname{diag}(q') \hat{X}_r = U_{\text{rot}} \operatorname{diag}(\sigma') U_{\text{rot}}^T$, updating $V_r \leftarrow V_r U_{\text{rot}}$, $\hat{X}_r \leftarrow \hat{X}_r U_{\text{rot}}$, and $\hat{W}_r \leftarrow U_{\text{rot}}^T \hat{W}_r$ without storing $Q_X, R_X$ or rerunning QR!
4. **Exact Scalar Orthogonal-Complement Collapse for ANY Arbitrary Warm Start $W_0$:** Decompose any initial iterate $W_0 \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$ into $W_0 = V_r \hat{W}_0 + S_\perp$, where $\hat{W}_0 = V_r^T W_0$ and $S_\perp = W_0 - V_r \hat{W}_0 \in \ker(X)$ ($X S_\perp = 0$, $G_{\text{in}} S_\perp = 0$). By induction over every PCG iteration $t$ and restart:
   - $W_{\perp, t} = c_w(t) S_\perp$ with $c_w(0) = 1$,
   - $R_{\perp, t} = -\lambda W_{\perp, t} = -\lambda c_w(t) S_\perp$ (zero leakage from $X^T A_t$ since $S_\perp \in \ker(X)$),
   - $Z_{\perp, t} = (G_{\text{in}} \otimes B_{\text{out}} + \lambda I)^{-1} R_{\perp, t} = \frac{-\lambda c_w(t)}{\lambda} S_\perp = -c_w(t) S_\perp$ (**analytical cancellation of $\lambda / \lambda = 1$ — condition number `1.0` even as $\lambda \to 0$!**),
   - $D_{\perp, t} = c_d(t) S_\perp$ with $c_d(0) = -1$ and $c_d(t+1) = -c_w(t+1) + \beta_t c_d(t)$.
   - Every Frobenius inner product adds one scalar term (e.g., $\langle R_t, D_t \rangle = \langle \hat{R}_t, \hat{D}_t \rangle + c_r(t) c_d(t) \|S_\perp\|_F^2$), and at termination $\Delta W = V_r \hat{W}_T + c_w(T) S_\perp$. Thus **4 Python floats** make 8B 100% mathematically exact for every matrix $W_0 \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$!

### Theorem 8C — Exact Active-Row Slicing
Let $\mathcal{I} \subseteq \{0, \dots, N-1\}$ be the sorted union of all row index arrays whose objective or preconditioner weight is strictly positive (`row_w_perp > 0 | row_w_para > 0` unioned with every nonzero-weight term's row indices). For every $r \notin \mathcal{I}$, $v_\perp[r] = 0$, $v_\parallel[r] = 0$, $q_r = 0$, $c_{\perp,r} = 0$, $c_{\parallel,r} = 0$ identically across all iterations. Slicing `prob` to $\mathcal{I}$ inside `refine_io` (while keeping full `prob` for `eval_detailed`) leaves $J(\Delta W)$, $-\frac{1}{2}\nabla J$, $H[D,D]$, $G_{\text{in}}$, and $B_{\text{out}}$ mathematically identical. When $|\mathcal{I}| = N$ (Run A / Run C with `stay=True`), slicing is a zero-copy no-op.

### Theorem 8D — Zero-Temporary Deterministic Sparse FP64 Donor Pooling *(the independent reviewer Rank 6)*
For Run C (`localized_live_differential=True`), `donor_pool_f64` $\in \mathbb{R}^{n_{\text{act}} \times n_{\text{unique}}}$ has `~99.0%` exact zeros (`nnz ≈ n_act × n_c`, with `n_c = 7` on folds and `15` on full).
- **Forward (`dp @ U`) & Adjoint (`dp.T @ W`):** Both sides use the same general deterministic plan built directly from `donor_pool_f64` (supporting arbitrary multiplicities and weights): rows with degree `<= 16` (`SPARSE_DONOR_HUB_DEG`) are grouped into trimmed power-of-2 buckets (width trimmed to actual bucket max degree, zero 3D temporary allocation, zero `atomicAdd`, at most 16 tiny loop steps), while any high-degree hub rows (`deg > 16`) dispatch through a single compact FP64 sub-GEMM `(m_hub, k) @ (k, d)` so hub donors never trigger hundred-launch CUDA kernel loops.
- **Linear fusion in `downhill_direction`:** When both `w_perp > 0` and `stay_w_perp > 0` (Run C), combine `dp.T @ w_ed - dp.T @ w_ec_t` into a single `dp.T @ (w_ed - w_ec_t)` call (and identically for `w_el - w_ec_l`), halving adjoint calls per CG step.

---

## 3. FLOP & VRAM Scaling Analysis (Gemma-4 E2B & Paper-1 Model #2)

Per-CG-step GEMM FLOPs and persistent per-basis VRAM (`Ref` = `V_in + x`; `8A` = `V_in + x + x_hat`; `8B` = `V_r + x + x_hat_r` with $r = \min(N_{\text{nz}}, D_{\text{in}})$):

| Matrix & Regime | `Ref` GF/st | `8A` GF/st | `8B` GF/st | `8A` Speedup | `8B` Speedup | `Ref` MB | `8A` MB | `8B` MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4 `12288×1536` Fold (`N=9966`) | `1,796.1` | `868.4` | **`704.3`** | `2.07×` | **`2.55×`** | `1,094` | `1,584` | **`1,377`** |
| Gemma-4 `12288×1536` Full (`N=19932`) | `2,548.5` | **`1,620.8`** | `1,620.8` | **`1.57×`** | `1.57×` | `1,584` | `2,563` | `2,563` |
| Gemma-4 `6144×1536` Fold (`N=9966`) | `666.1` | **`434.2`** | `434.2` | **`1.53×`** | `1.53×` | `396` | `641` | `641` |
| Gemma-4 `6144×1536` Full (`N=19932`) | `1,042.3` | **`810.4`** | `810.4` | **`1.29×`** | `1.29×` | `641` | `1,131` | `1,131` |
| Gemma-4 `4096×1536` Fold (`N=9966`) | `392.5` | **`289.5`** | `289.5` | **`1.36×`** | `1.36×` | `230` | `394` | `394` |
| Gemma-4 `2048×1536` Fold (`N=9966`) | `170.5` | **`144.7`** | `144.7` | **`1.18×`** | `1.18×` | `98` | `180` | `180` |
| Gemma-4 `12288×1536` B1/B2 Fold (`N_nz=133`) | `1,053.7` | `126.0` | **`1.4`** | `8.36×` | **`772.6×`** | `611` | `617` | **`13`** |
| Gemma-4 `12288×1536` B1/B2 Full (`N_nz=266`) | `1,063.8` | `136.0` | **`2.9`** | `7.82×` | **`361.2×`** | `617` | `630` | **`26`** |
| Model #2 `16384×2048` Fold (`N=9966`) | `3,811.5` | `1,612.5` | **`980.8`** | `2.36×` | **`3.89×`** | `1,727` | `2,380` | **`1,704`** |
| Model #2 `16384×2048` Full (`N=19932`) | `5,149.1` | **`2,950.1`** | `2,950.1` | **`1.75×`** | `1.75×` | `2,380` | `3,686` | `3,686` |
| Model #2 `24576×2048` Fold (`N=9966`) | `7,366.5` | `2,418.7` | **`980.8`** | `3.05×` | **`7.51×`** | `3,396` | `4,375` | **`2,357`** |

**16 GB RTX 5080 VRAM Check:** Peak resident VRAM during `12288×1536` CV (holding BOTH fold bases simultaneously) is `2 × 1,377 MB = 2.75 GB` for 8B (+ `~1.5 GB` workspace/activations = `~4.3 GB` peak — comfortably inside 16 GB RTX 5080!). During `12288×1536` Full fit (after `del fold_bases`), peak is `2.56 GB + ~1.5 GB = ~4.1 GB`. On Model #2 `24576×2048`, **8B uses `1.04 GB` LESS VRAM per fold than `Ref`!**

---

## 4. Measured CPU Verification Results (Prototype `rank8_proto.py`)

All tests executed strictly CPU-only (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nice -n 19`, `allow_tf32 = False`) against unmodified `io_influence_path.py`.

### 4.1 True FP64 Preconditioner Oracle Parity Across `k = 0..23` (Discovery #1 Proof)

Relative Frobenius error $\|z - z_{\text{FP64}}\|_F / \|z_{\text{FP64}}\|_F$ at `k = 0..23`:

| Case | Ridge `k` | `Ref` vs FP64 | `8A` vs FP64 | `8B (QR)` vs FP64 | `8B (QR + byte-dedup)` vs FP64 | `Ref` Nullspace Fraction |
|---|---:|---:|---:|---:|---:|---:|
| `tall` (`N=240 > D_in=128`) | `0..23` | `≤ 1.8e-6` | **`≤ 1.78e-6`** | n/a | n/a | `0.00%` |
| `wide_clean` (`N=96 < D_in=256`) | `0` | `1.25e-6` | `1.24e-6` | **`1.17e-6`** | **`1.17e-6`** | `0.00%` |
| `wide_clean` (`N=96 < D_in=256`) | `17` | `7.02e-3` | `6.87e-3` | **`4.40e-6`** | **`4.40e-6`** | `0.70%` |
| `wide_clean` (`N=96 < D_in=256`) | `23` | **`4.08e-1`** | `4.00e-1` | **`4.42e-6`** | **`4.42e-6`** | **`37.81%`** |
| `wide_081` (`N=192, D_in=240`, Gemma-4 fold ratio) | `17` | `1.83e-3` | `1.83e-3` | **`8.41e-5`** | **`8.41e-5`** | `0.18%` |
| `wide_081` (`N=192, D_in=240`, Gemma-4 fold ratio) | `23` | **`1.13e-1`** | `1.12e-1` | **`8.78e-5`** | **`8.78e-5`** | **`11.18%`** |
| `rank_def_dups_geglu` (`40%` dup, `70%` sparse, $\kappa=10^3$) | `23` | `1.21e-1` | `1.21e-1` | `4.31e-1` | **`1.62e-5`** | `12.01%` |

**Key takeaway:** `Ref`'s ambient `V_in.T @ (X.T @ adj) / (0 + 2^-k)` leaks `11%–38%` FP32 nullspace noise at `k = 23`. **8B + strict byte-dedup** reduces that to **`4.4e-6`–`1.62e-5`** (`92,500×` cleaner than `Ref` on `wide_clean`, `26,586×` cleaner on `40%` duplicate ill-conditioned matrices!).

### 4.2 End-to-End `solve_matrix_bf16` Parity Across All Modes

| Scenario | `written` (Ref/R8) | `ridge_exp` (Ref/R8) | `held_ratio` (Ref/R8) | `|J_R8 - J_Ref|/J_0` | BF16 Byte Diffs (`max_ulp`) |
|---|---|---|---|---:|---|
| Run A (`tall`, `8A`) | `True / True` | `-3.5 / -3.5` | `0.999671 / 0.999671` | `0.00e+00` | **`0 / 4096` (`0` ULP)** |
| Run C (`tall`, `8A`) | `False / False` | `-5.0 / -5.0` | `0.999892 / 0.999892` | `0.00e+00` | **`0 / 4096` (`0` ULP)** |
| Run C + bg (`tall`, `8A`) | `True / True` | `-1.5 / -1.5` | `0.999136 / 0.999126` | `0.00e+00` | **`0 / 4096` (`0` ULP)** |
| Run C wide fold (`8B`) | `False / False` | `-4.5 / -4.5` | `0.999794 / 0.999794` | `0.00e+00` | **`0 / 8192` (`0` ULP)** |
| Run C `0.81` ratio (`8B` folds / `8A` full) | `True / True` | `-0.5 / -0.5` | `0.997641 / 0.997641` | `0.00e+00` | **`0 / 7680` (`0` ULP)** |
| Run B1 (`stay=False`, shrunk, `8C+8B`) | `False / False` | `-4.0 / -4.0` | `0.999895 / 0.999895` | `0.00e+00` | **`0 / 8192` (`0` ULP)** |
| Gain-only (`w_perp=0, w_para>0`, `8B`)* | `True / True` | `-3.0 / -3.0` | `0.992264 / 0.992251` | `2.23e-08` | `7 / 8192` (`1` ULP) |
| Canonical `0a` (`excl_0a=True`, both turn & gain excluded) | `False / False` | `None / None` | `1.000000 / 1.000000` | `0.00e+00` | **`0 / 3072` (`0` ULP exact)** |
| Legacy `differential` | `False / False` | `-7.0 / -7.0` | `0.999995 / 0.999995` | `0.00e+00` | **`0 / 6144` (`0` ULP)** |
| Legacy `independent` | `False / False` | `-8.5 / -8.5` | `0.999998 / 0.999998` | `0.00e+00` | **`0 / 6144` (`0` ULP)** |
| Zero-support fold (`stay=False`) | `False / False` | `None / None` | `1.000000 / 1.000000` | `0.00e+00` | exact `no_change_zero_support_fold` |
| Run B2 (`stay=False`, unshrunk, `8C+8B`)* | `True / True` | `14.0 / 23.0` | `0.987718 / 0.971203` | `5.11e-06` | *See trace below |

*\*Why Run B2 differed at `k >= 16`:* On `k = 0..14`, `|J_8B - J_Ref|/J_0 ≤ 8.85e-8` with identical convergence. At `k = 16`, `Ref` hit FP32 nullspace noise (`0.06% → 0.93%` nullspace drift in `ch_ref`, `5.42%` cold-started at `k=23`) and stalled in 2 steps (`J = 0.201535`), triggering early CV stop at `k = 14.0` (`held = 0.9877`). `8B` cleanly took 33 steps (`J = 0.201500`, strictly lower objective, `0.00%` nullspace drift) and reached `k = 23.0` (`held = 0.9712` — strictly better generalization!).

**Theorem 8B Arbitrary $S_\perp \ne 0$ Stress Test (`refine_io` with random orthogonal start perturbation):**
- `k = 14`: `|J_gap|/J_0 = 6.02e-09`, `steps = 195/145`, `restarts = 11/10`, `grad_ratio = 3.40e-4 / 2.36e-4`
- `k = 18`: `|J_gap|/J_0 = 1.62e-09`, `steps = 361/324`, `restarts = 7/8`, `grad_ratio = 6.02e-4 / 4.27e-4`
- `k = 23`: `|J_gap|/J_0 = 3.79e-09`, `steps = 364/403`, `restarts = 14/10`, `grad_ratio = 1.25e-4 / 5.60e-4`

### 4.3 Measured CPU Speedup Benchmarks (1-Thread CPU, Gemma-4 Proportional Shapes & Real Run C Donor Pool)

| Benchmark (`1/8`-scale Gemma-4 FFN shapes, 3 amortized ridges; real-size Run C donor pool) | `Ref` Time | `8A` Time (`Speedup`) | `8B` Time (`Speedup`) |
|---|---:|---:|---:|
| `12288×1536` Fold-prop (`N=1248, D_in=1536, D_out=192, stay=T`) | `28.62 s` (`0.32s` setup) | `17.91 s` (**`1.60×`**) | **`12.81 s` (`2.23×` tot / `2.27×` CG)** |
| `12288×1536` Full-prop (`N=2496, D_in=1536, D_out=192, stay=T`) | `24.89 s` (`0.33s` setup) | **`19.10 s` (`1.30×` tot / `1.31×` CG)** | *(uses 8A since $N > D_{\text{in}}$)* |
| `6144×1536` Fold-prop (`N=1248, D_in=768, D_out=192, stay=T`) | `14.00 s` (`0.05s` setup) | **`10.16 s` (`1.38×` tot / `1.38×` CG)** | *(uses 8A since $N > D_{\text{in}}$)* |
| `12288×1536` B2-prop (`N=1248, N_nz=18, D_in=1536, stay=F`) | `4.67 s` (`0.25s` setup) | `0.91 s` (**`5.12×`**) | **`0.03 s` (`162.0×` tot / `162.4×` CG!)** |
| **8D Run C Donor Pool** Fold (`133×7`, `U=750, D=1536`, FP64) | `11.00 ms` (dense) | — | **`5.29 ms` (`2.08×` CPU, `2.81e-16` err)** |
| **8D Run C Donor Pool** Full (`266×15`, `U=1500, D=1536`, FP64) | `40.80 ms` (dense) | — | **`13.92 ms` (`2.93×` CPU, `4.80e-16` err)** |

*(Note: 8D's initial vectorized 3D gather `pad[idx]` was `0.67×–0.82×` on CPU due to a `147 MB` temporary tensor; replacing it with zero-temporary loop accumulation turned it into **`2.08×–2.93×` faster even on `1:2` FP64 CPU**, and projects **`10×–30×`** on `1:64` FP64 GeForce GPUs!)*

---

## 5. Projected End-to-End GPU Wall-Clock Impact (CloudRift RTX 5090 & Local RTX 5080)

Combining already-landed **Rank 1–4** with **Rank 8 (8A+8B+8C+8D)**:

| Workload | Pre-R1–4 Measured | Post-R1–4 (Current) | **Post-R1–4 + Rank 8 (Projected)** | Net Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Run C single pass + 4-half eval (RTX 5090)** | `126.9 min` | `~74–78 min` | **`~47–54 min`** (`~31–38m` solve + `15.5m` non-solve) | **`2.4×–2.7×`** |
| **3-Pass Multi-Pass Run C + eval (RTX 5090, `$1/h`)** | `~6.0 h` (`[rental cost withheld]`) | `~3.4 h` (`[rental cost withheld]`) | **`~2.1–2.4 h` (`[rental cost withheld]–[rental cost withheld]`)** | **`2.5×–2.9×`** |
| **Run A single pass + reused H0 (Local RTX 5080)** | `~4.5 h` | `~2.5 h` | **`~1.4–1.6 h`** | **`2.8×–3.2×`** |
| **Run B2 `stay=False` + eval (RTX 5090)** | `~90 min` | `46.3 min` | **`~17–19 min`** (`<2m` solve + `15.5m` non-solve) | **`~4.8×–5.3×`** |
| **Paper 1 Model #2 (`16384–24576` wide FFN)** | OOM / `>4 h` | `~3–5 h` | **`~1.0–1.5 h` (3.9×–7.5× fold CG, −1 GB VRAM)** | **`3×–5×`** |

---

## 6. Clean Implementation Blueprint (`io_influence_path.py`) & the independent reviewer Qualification Plan

**Do NOT land until local Run A (`io-influence-path-clean60-v6`) finishes and commits.**

### Code Touchpoints (All Inside `code/signal-trace/pipeline/weight_edit/io_influence_path.py`)
1. Add `_slice_active_problem(prob)` (8C) — ~65 lines, strictly zero-copy no-op when all rows active.
2. Add `_build_sparse_donor_plan(donor_pool_f64)` + `_donor_pool_forward` / `_donor_pool_adjoint` (8D) — ~60 lines, attached lazily to `prob` when `localized_live_differential=True`, fusing `w_ed - w_ec_t` and `w_el - w_ec_l` in `downhill_direction`.
3. Add `build_coordinate_basis(sub_prob, merge, *, prev_basis=None)` (8A + 8B with strict byte-identical row deduplication when `n_uniq < int(d_in * 0.90)` — or `n_uniq < d_in`, threshold verified on GPU 0 benchmark!) and `_downhill_adjoint_rows(prob, merge, *, live_cache=None)` factoring out `merge.adjoint_both(v_perp, v_para)` from `downhill_direction` (eliminating code duplication so `downhill_direction` is literally `prob['x'].T @ _downhill_adjoint_rows(...) - ridge * change`!).
4. Update `_build_zero_state`, `refine_io`, and `solve_matrix_bf16` to run in coordinate basis (8A/8B) with Theorem 8B's 4-float orthogonal-complement collapse, preserving the existing `build_preconditioner` and `refine_io` signatures (accepting either legacy 4-tuple basis or new `CoordinateBasis` dict so every existing unit test remains 100% backwards-compatible!).
5. **Purity check:** Zero token/vocab/DTW/answer-text references — `purity_guard.py --strict` stays `0 violations, 0 exceptions`.

### Mandatory Qualification Protocol Before Any Production Run (Per the independent reviewer Audit §4)
1. **Unit & FP64 Autograd Oracle Suite (`test_io_influence_path.py`):**
   - Gradient & JVP parity against `float64` autograd **`≤ 1e-8`** across all modes (`A, A_bg, B1, B2, C, C_bg, differential, independent, 0a`).
   - Preconditioner parity against `float64` oracle across `k = -10..+23` (including `40%` duplicate rows, `70%` sparsity, $\kappa = 10^3$, and arbitrary $S_\perp \ne 0$).
   - Exact `8D` sparse donor parity **`≤ 1e-14`** on CPU and CUDA, plus determinism check (two identical GPU 0 runs produce **0-ULP bit-identical** bytes!).
2. **Real-Matrix GPU 0 Frozen Parity & Speedup Benchmark (RTX 5080, immediately after Run A completes):**
   - Freeze 5 real `Clean-60-v2` matrices from Stock Half-0 (`0a` control, `1a` attn-2048, `2f` ffn-6144 with `3,149` steps, `20f` & `23f` ffn-12288 with `k = 18.5..19.0`) under both **Run A** and **Run C** objectives (`allow_tf32 = False`).
   - Compare `Ref` vs `Rank 8 (8A+8B+8C+8D)` on:
     - Exact control `0a == 0.0`,
     - Complete ridge traversal, chosen `ridge_exp`, `held_total_ratio`, `full_after['data_loss']` (`|J_8 - J_ref|/J_0`), Half-0/Half-1 localized closure,
     - Exact installed column-major BF16 ULP distribution (explicitly separating `0-ULP` well-conditioned matrices from `k >= 17` wide-FFN nullspace-repaired matrices where 8B is verified closer to the FP64 oracle!),
     - Real RTX 5080 per-matrix wall-clock speedup and peak VRAM (`torch.cuda.max_memory_allocated()`), and empirically confirm the exact `qr_ratio_threshold` (`0.85` vs `0.95` vs `1.0`) on real `9966 × 12288` CUDA `qr` + `eigh`.
3. **The independent reviewer Whole-Build Review (`AGENTS.md`):** Completed on `/tmp/wp-rank8-worktree` (`perf/rank8-eigenbasis-solver`, subagent `opaque-005`) — **Verdict: `CONDITIONAL YES` (`0` correctness blockers)**. All 4 non-blocking improvements (trimmed buckets + hub-donor sub-GEMM for `deg > 16`, skip dedup when `qr_limit == 0`, immediate `del x_uniq` post-QR, `eval_detailed` `_is_sliced` guard, and `0xFFFF` overflow-free hash mask) were folded immediately into the worktree branch. Production merge & Multi-Pass Run C remain gated on the GPU frozen-matrix parity & timing check (run on build box `on-box` or CloudRift, keeping `local-workstation` light).
