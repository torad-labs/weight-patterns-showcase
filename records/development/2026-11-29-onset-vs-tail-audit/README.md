# Pure-Computation Onset-vs-Tail & Weight-Ratio Audit (`Clean-60-v2` vs `v6`), November 29, 2026

Zero tokens or answer text read ([audit_onset_vs_tail.py](audit_onset_vs_tail.py), [onset-vs-tail-report.json](onset-vs-tail-report.json), `63.58 s` on GPU 0; read-only on `studies/04-round-2-overlap/`; zero `reserved-40*` access).

## 1. Pure-Computation Active-Step Composition on `Clean-60-v2` Half 0 (`266` active steps across `15` wrong traces)

Splitting each wrong trace strictly by offset from its first pure-computation `Emergent` threshold crossing `t_onset = min { t : z_emerge(t) > tau_emerge }` (`tau_emerge = 0.25945`):

| Bucket (relative to `t_onset`, zero tokens) | Steps | Share of Active | `v7` Pass-2 Gap RMS | `v7` Pass-2 `wrong_proj` | `v7` Pass-2 `sq_closed` | `v7` Pass-2 `net_sep` |
|---|---:|---:|---:|---:|---:|---:|
| `intact_pre_onset` (`t < t_onset`) | `3,103` | — | `0.1188` | `+0.2%` | `+0.3%` | `+0.2%` |
| `pre_onset_5` (`[t_onset-5, t_onset-1]`) | `75` | — | `0.1509` | `+1.0%` | `+1.8%` | `+1.0%` |
| `first_crossing_1` (`t == t_onset`) | `15` | `5.6%` | `0.1641` | `+2.1%` | `+3.7%` | `+1.8%` |
| `onset_window_5` (`[t_onset, t_onset+4]`) | `35` | `13.2%` | `0.1589` | `+2.0%` | `+3.8%` | `+1.7%` |
| `mid_window_6_20` (`[t_onset+5, t_onset+19]`) | `36` | `13.5%` | `0.1406` | `+3.5%` | `+6.6%` | `+3.0%` |
| `tail_gt20` (`t >= t_onset+20`) | `195` | **`73.3%`** | `0.1430` | `+2.7%` | `+5.2%` | `+2.2%` |
| `all_active` (`gamma > 0`) | `266` | `100.0%` | `0.1431` | `+3.0%` | `+5.8%` | `+2.5%` |
| `intact_post_onset` (`gamma == 0, t > t_onset`) | `4,233` | — | `0.1358` | `+0.3%` | `+0.5%` | `+0.3%` |

**Takeaways on Onset vs Tail:**
1. The continuity review's structural observation holds on `Clean-60-v2`: **`73.3%`** (`195/266`) of active `Emergent` steps lie `>= 20` steps after first crossing (`t_onset_frac` median `0.373`, `peak_offset` median `42.0` steps, `span` median `292.0` steps).
2. However, even in heavily damped `v7` Pass 2, the edit closed **`+3.7%`** at the exact first crossing (`first_crossing_1`) and **`+3.8%`** in `[0..+4]` alongside `+5.2%` in the tail (`+5.8%` overall) — onset movement is real (~65% of tail rate), not zero.
3. Restricting localization purely to `onset_window_5` (`35` steps) collapses `gc_turn` to `1.87` and gates out **`40/69`** matrices under `G > 2C`. So training must retain all active steps while reporting Onset vs Tail separately.

## 2. Weight-Ratio & Depth Profile Bombshell (`Old-60 v6` vs `Clean-60-v2` at `step_scale = 1.0`)

| Cohort / Scope (`69` non-`0a` matrices) | Gated In (`G > 2C`) | Med `gc_turn` | Med `sigma` | Med `ask_ss1` | Med `stay / act` | Med `(3*stay + c_mean) / act` | Med `cos(W_act, C_donor)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old Cohort 60 (`v6` `build.jsonl`) | `69 / 69` | `11.97` | `0.916` | `0.0825` | — | — | — |
| **`Clean-60-v2` (all active, `step_scale=1.0`)** | **`65 / 69`** (`29a,32f,33f,34a` out) | **`3.94`** | `0.746` | `0.0524` | **`10.5×`** | **`200.5×`** (`c_mean/stay = 16.7×`) | **`0.899`** |

Depth profile on `Clean-60-v2`:
- `early_0f_7f`: `cos(W, C) = 0.9225`, `gc = 3.56`, `ask_ss1 = 0.0449`
- `spill_8a_14f`: `cos(W, C) = 0.8440`, `gc = 4.38`, **`ask_ss1 = 0.1301`** (largest ask right in the spillover zone!)
- `mid_15a_28f`: `cos(W, C) = 0.9113`, `gc = 5.27`, `ask_ss1 = 0.0542`
- `late_29a_34f`: `cos(W, C) = 0.8886`, `gc = 2.29`, **`ask_ss1 = 0.0093`** (`29a, 32f, 33f, 34a` gated out!)

## 3. Direct Implications for Runs A, B1, B2, and C
- **Run A (`Clean-60-v2`, unmodified `/6`)** establishes whether `gc = 3.94` with `200.5×` total staying curvature and `4` late matrices gated out still closes cleanly.
- **Run B1 (`stay_terms=False`)** isolates the `200.5×` staying clamp; **Run B2 (`stay_terms=False, unshrunk=True`)** ALSO restores `29a/32f/33f/34a` and unshrinks `0.0524 → 0.1431` raw gap.
- **Run C (`localized_live_differential=True`)** directly attacks the `0.844–0.923` collinear overlap in `8a–14f` (where `ask_ss1 = 0.1301` is `3×–14×` larger than other bands!) by canceling shared `W`/`C` drift algebraically inside the active residual.
