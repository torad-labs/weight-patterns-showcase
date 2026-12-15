# Stage 2: Non-Physics Capability Discovery (`symbolic_rank_order`) Across All 105 Merges & Architectural Regions

**Date:** December 2, 2026 (06:50–07:27 AM CT)  
**Mode:** Strictly read-only on Stock Gemma 4 E2B (`0` training, `0` weight edits, `0` physics, `0` numbers/arithmetic in target capability; `verify_round2.py`: `no drift`).  
**Master Session Catalog:** [`../2026-12-02-session-experiments-master-index/README.md`](../2026-12-02-session-experiments-master-index/README.md)

## Scripts & Saved Data Artifacts (5 Experiments)
1. **Scout Round 1 (`36` prompts, `3` domains):** [`scout_nonphysics_domains.py`](scout_nonphysics_domains.py) → [`scout_results.json`](scout_results.json)
2. **Scout Round 2 (`40` un-hinted natural prompts, `3` domains):** [`scout_round2_natural.py`](scout_round2_natural.py) → [`scout2_results.json`](scout2_results.json)
3. **Scout Round 3 (`36` initial + `32` expanded prompts, `3` domains):** [`scout_round3_sweetspot.py`](scout_round3_sweetspot.py) → [`scout3_results.json`](scout3_results.json)
4. **Main 3-Sweep 105-Merge, Perturbation & Neck-Channel Discovery:** [`run_stage2_nonphysics_discovery.py`](run_stage2_nonphysics_discovery.py) → [`stage2_nonphysics_discovery_results.json`](stage2_nonphysics_discovery_results.json)
5. **`0a`-Deconfounded & Cross-Domain Physics-vs-Order Neck Verification:** [`verify_stage2_0a_and_physics_neck.py`](verify_stage2_0a_and_physics_neck.py) → [`stage2_deconfounded_and_crossdomain.json`](stage2_deconfounded_and_crossdomain.json)

---

## 1. Non-Physics Domain Scouting: Three Experimental Rounds (`112` Distinct Prompts Across `9` Candidate Capabilities)

To avoid cherry-picking or imposing physics geometry on another task, we ran three progressive Stock scouting rounds until finding a non-numeric multi-operation capability in Stock's natural partial-competence regime (`~60%–75%` exact):

| Experiment | Script & Artifact | Domain Tested | Zero Numbers? | Stock Exact | Empirical Outcome & Failure Mode Analysis |
|---|---|---|:---:|---:|---|
| **Scout Round 1** (`06:52 AM CT`) | [`scout_nonphysics_domains.py`](scout_nonphysics_domains.py) · [`scout_results.json`](scout_results.json) | `pointer_swap` (`ps-01..12`, 3-step indirect container swaps) | Yes | `12/12` (`100%`) | Ceiling (`199–254` tokens); indirect value-addressed swaps tracked without error. |
| **Scout Round 1** | [`scout_nonphysics_domains.py`](scout_nonphysics_domains.py) · [`scout_results.json`](scout_results.json) | `epistemic_chain` (`ep-01..12`, multi-stage credential status updates) | Yes | `11/12` (`91.7%`) | Near-ceiling; single failure `ep-03` (`579` tokens) exhibited goal-contamination (*"we assume the process is successful if the final state meets the requirement"* → `VALID/YES` vs `REVOKED/NO`). |
| **Scout Round 1** | [`scout_nonphysics_domains.py`](scout_nonphysics_domains.py) · [`scout_results.json`](scout_results.json) | `conditional_policy` (`cp-01..12`, multi-clause rule gating) | Yes | `12/12` (`100%`) | Ceiling (`179–215` tokens). |
| **Scout Round 2** (`06:57 AM CT`) | [`scout_round2_natural.py`](scout_round2_natural.py) · [`scout2_results.json`](scout2_results.json) | `legal_inversion` (`leg-01..16`, 3-court affirm/vacate/overturn chains) | Yes | `16/16` (`100%`) | Ceiling (`109–395` tokens) even on triple-negation `PERMITTED → vacated → overturned` chains without format hints. |
| **Scout Round 2** | [`scout_round2_natural.py`](scout_round2_natural.py) · [`scout2_results.json`](scout2_results.json) | `ego_compass` (`ec-01..12`, 3-turn egocentric heading composition) | Yes | `12/12` (`100%`) | Ceiling (`59–112` tokens). |
| **Scout Round 2** | [`scout_round2_natural.py`](scout_round2_natural.py) · [`scout2_results.json`](scout2_results.json) | `narrative_alias` (`na-01..12`, multi-hop alias rebinding) | Yes | `12/12` (`100%`) | Ceiling (`261–899` tokens). |
| **Scout Round 3** (`07:03 AM CT`) | [`scout_round3_sweetspot.py`](scout_round3_sweetspot.py) · [`scout3_results.json`](scout3_results.json) | `knights_knaves` (`kk-01..12`, 3-speaker Boolean truth/liar deduction) | Yes | `12/12` (`100%`) | Ceiling (`294–611` tokens). |
| **Scout Round 3** | [`scout_round3_sweetspot.py`](scout_round3_sweetspot.py) · [`scout3_results.json`](scout3_results.json) | `timezone_schedule` (`tz-01..12`, cross-timezone flight + layover offset) | No | `12/12` (`100%`) | Ceiling (`226–308` tokens, `0` sign-flip errors). |
| **Scout Round 3** *(Selected)* | [`scout_round3_sweetspot.py`](scout_round3_sweetspot.py) · [`scout3_results.json`](scout3_results.json) | **`symbolic_rank_order`** (`rk-01..12` initial → `32`-case `sro-*` cohort) | **Yes** | **`9/12` (`75.0%`) → `22/32` (`68.8%`)** | **Natural partial-competence sweet spot!** Exposed two distinct non-numeric failure modes (`rk-05` removal-shift bug; `rk-10, rk-12` stale-state ordinal query readback). |

### Selected Non-Physics Cohort Structure (`32` Cases in [`stage2_nonphysics_discovery_results.json`](stage2_nonphysics_discovery_results.json))
Zero-number `symbolic_rank_order` (`18/24` exact on Tier-A Runner Line + `4/8` exact on Tier-C Archivist Shelf = **`22/32` full exact, `25/32` order exact**):
- **Sequence of Operations:** `Op 1` (adjacent swap) → `Op 2` (cut & reinsert immediately *in front of* `Y`) → `Op 3` (cut & reinsert immediately *behind* `Z`) → `Op 4` (ordinal query + `YES/NO` verdict).
- **`Op 3` Compositional Removal-Shift Error (`7/32`):** When `X` starts ahead of `Z` in `[..., X, ..., Z, ...]`, stepping `X` out shifts `Z` forward by one slot before reinserting *behind* `Z`. Stock solves this cleanly on some instances (`sro-a-g2-p0`) and misses the index shift on isomorphic instances (`sro-a-g1,3,4,5,6-p0`, `sro-c-g1,2-p0`).
- **`Op 4` Stale-State Readback Error (`3/32`):** Stock writes the exact final 4-tuple order after `Op 3` (`order_exact = True`), then answers the `Op 4` ordinal query using the **stale `Op 2` position** (`sro-a-g3-p2`, `sro-c-g1,2-p2`).

---

## 2. Main 3-Sweep Discovery & `0a`-Deconfounded Verification ([`run_stage2_nonphysics_discovery.py`](run_stage2_nonphysics_discovery.py), [`verify_stage2_0a_and_physics_neck.py`](verify_stage2_0a_and_physics_neck.py))

### 2.1 Sweep 1: All-105-Merge Scan — Sub-Block Division of Labor (`FFN` in Physics vs. Shared-KV `Attention` in Symbolic Ordering)

Scanning all **105 merges (`L0..34` × `{attn, ffn, ple}`)** with zero layer preference overturned any assumption that `33f` is universal across domains:
- In **Physics (`Clean-60-v2`)**, binary operator-sign composition (`+m g d` vs `-Q`) separated in **late Stage-II `FFN`** (`33f = 0.895–0.976`, `29f = 0.862`, `32f = 0.838`) while `29a, 32a` sat at chance (`0.35–0.58`).
- In **Zero-Number `symbolic_rank_order`**, **`33f` FFN dropped to `0.6558` on `Op 3` errors (`20f = 0.5455`, `29f = 0.6883`)!** Instead, successive-operation relationships moved into **Stage-II Shared-KV `Attention` (`a`) merges**:

#### Table 2A: Pre-Emission `Op 3` Compositional Errors (`cos(T(Op2), T(Op3))`, Full Cohort vs. Identical-Token `tok[Op2] == tok[Op3]` Subset `n_ok = 19, n_err = 7`)

| Merge | Kind | All-29 `sym_AUROC` | Identical-Token `sym_AUROC` | Identical-Token `OK` Mean `cos(Op2, Op3)` | Identical-Token `Op3Err` Mean `cos(Op2, Op3)` | Role / Comparison |
|---|---|---:|---:|---:|---:|---|
| **`0a`** | `attn` | `0.7468` | `0.7068` | `+0.9416` *(all)* | `+0.9996` *(all)* | Sequence-length / token baseline |
| **`26a`** | **`attn`** | **`0.9416`** | **`0.9323`** | **`+0.8687`** | **`+0.9202`** | **#1 Stage-II sliding-KV reader** (over-collinear `Op2 ↔ Op3` on error) |
| `16p` | `ple` | `0.8831` | `0.8647` | `+0.9969` | `+0.9983` | Near-unit static token gate |
| **`16f`** | **`ffn`** | **`0.8701`** | **`0.8496`** | **`+0.8304`** | **`+0.9017`** | Stage-II re-entry gateway FFN |
| **`16a`** | **`attn`** | **`0.8636`** | **`0.8421`** | **`+0.7740`** | **`+0.8344`** | Stage-II re-entry gateway Attention (`op1↔op3 = 0.9286`) |
| `15f` | `ffn` | `0.8571` | `0.8346` | `+0.9671` | `+0.9832` | First post-neck FFN |
| **`24a`** | **`attn`** | **`0.8506`** | **`0.8271`** | **`+0.6470`** | **`+0.7462`** | Stage-II global-KV (`L14`) reader |
| `20f` / `29f` / `33f` | `ffn` | `0.5455 / 0.6883 / 0.6558` | — | `+0.7573 / +0.7146 / +0.8519` | `+0.7492 / +0.8589 / +0.9473` | Physics scalar-FFN hubs weak on symbolic slot shift |

#### Table 2B: `Op 4` Stale-Readback Errors (`0a`-Orthogonalized `cos(T_⊥(Op4), T_⊥(Op3)) - cos(T_⊥(Op4), T_⊥(Op2))`)

**`9 of the top 11` merges across all 105 merges are `Attention` (`a`) merges**, with clean opposite-sign alignment (`> 0` live `Op 3` alignment on valid answers vs `< 0` stale `Op 2` alignment on errors):

| Rank | Merge | Kind | `0a`-Orthogonalized `sym_AUROC` | Valid Mean (`Live − Stale`) | Stale-Error Mean (`Live − Stale`) |
|---:|---|---|---:|---:|---:|
| 1 | **`33a`** | **`attn`** | **`1.0000`** | **`+0.0131`** | **`-0.0181`** |
| 2 | **`22a`** | **`attn`** | **`0.9474`** | **`+0.0830`** | **`-0.0334`** |
| 3 | **`29a`** | **`attn`** | **`0.8947`** | **`+0.0352`** | **`-0.0287`** |
| 4 | `21f` | `ffn` | `0.8772` | `-0.0293` | `+0.0161` |
| 5 | **`32a`** | **`attn`** | **`0.8596`** | `-0.0065` | `-0.0536` |
| 6 | **`17a`** | **`attn`** | **`0.8596`** | **`+0.0084`** | **`-0.0889`** |
| 7 | `12p` | `ple` | `0.8421` | `-0.0282` | `+0.0287` |
| 8 | **`11a`** | **`attn`** | **`0.8421`** | **`+0.0704`** | **`-0.0141`** |
| 9 | `2f` | `ffn` | `0.8246` | `-0.0466` | `+0.0065` |
| 10 | **`19a`** | **`attn`** | **`0.8246`** | **`+0.0210`** | **`-0.0528`** |
| 11 | **`16a`** | **`attn`** | **`0.8246`** | **`+0.0454`** | **`-0.0494`** |

---

### 2.2 Sweep 2 & Cross-Domain Verification: Universal `L15 → L16` Shared-KV Re-Entry Law Across the `L13/L14` Neck

Splitting the two sole causal channels passing from Stage I (`L0–14`) into Stage II (`L15–34`)—the `0.02856`-scaled `l_out-14` residual stream vs. the `KV_{13,14}` shared-KV memory tape—across all 20 Stage-II layers (`L15..L34`) revealed virtually identical mediation profiles in **Physics** and **Zero-Number Symbolic Queue Ordering** ([`stage2_deconfounded_and_crossdomain.json`](stage2_deconfounded_and_crossdomain.json)):

| Stage-II Layer | Attention Scope | Physics `KV_{13,14}` Ratio | Physics `Res14` (`l_out-14`) Ratio | Symbolic Order `KV_{13,14}` Ratio | Symbolic Order `Res14` (`l_out-14`) Ratio |
|---|---|---:|---:|---:|---:|
| **`L15`** *(Entry)* | Sliding (`L13` KV) | `0.6378` | `0.6645` | `0.5548` | `0.7276` |
| **`L16`** *(Gateway)* | Sliding (`L13` KV) | **`0.9203`** | **`0.2630`** | **`0.8894`** | **`0.3240`** |
| `L17` / `L18` | Sliding (`L13` KV) | `0.9514` / `0.9581` | `0.1842` / `0.1758` | `0.8884` / `0.8767` | `0.3005` / `0.3081` |
| **`L19`** | **Global (`L14` KV)** | **`0.9473`** | **`0.1736`** | **`0.8636`** | **`0.3131`** |
| `L20` / `L21` / `L22` | Sliding (`L13` KV) | `0.9418 / 0.9436 / 0.9388` | `0.1918 / 0.2040 / 0.2098` | `0.8451 / 0.8451 / 0.8365` | `0.3543 / 0.3572 / 0.3795` |
| `L23` / **`L24` (Global)** | Sliding / Global | `0.9332` / `0.9428` | `0.2170` / `0.2031` | `0.8061` / `0.8638` | `0.4251` / `0.3718` |
| `L25` / `L26` / `L27` | Sliding (`L13` KV) | `0.9588 / 0.9567 / 0.9547` | `0.1822 / 0.1778 / 0.1785` | `0.8875 / 0.8817 / 0.8793` | `0.3316 / 0.3236 / 0.3190` |
| `L28` / **`L29` (Global)** | Sliding / Global | `0.9482` / `0.9480` | `0.1835` / `0.1845` | `0.8839` / `0.8960` | `0.3209` / `0.3240` |
| `L30` / `L31` / `L32` | Sliding (`L13` KV) | `0.9479 / 0.9476 / 0.9555` | `0.1874 / 0.1858 / 0.1883` | `0.8924 / 0.8951 / 0.8992` | `0.3158 / 0.3077 / 0.3095` |
| `L33` / **`L34` (Global)** | Sliding / Global | **`0.9584`** / `0.8848` | `0.1938` / `0.2506` | **`0.8899`** / **`0.9219`** | `0.3132` / `0.3040` |

`L16` (`16a`) is a domain-general architectural gateway where Stage II transitions from the compressed `l_out-14` trunk (`~66%–73%` at `L15`) to reading `84%–96%` of its operational state directly from the `L13/L14` shared-KV tape.

---

### 2.3 Sweep 3: 10-Family BPE-Length-Locked 4-Arm `prefill_end` Perturbation Geometry (`R_op2 ∧ R_op3`)

Across 10 BPE-length-locked 4-arm `symbolic_rank_order` families at `prefill_end`, coordinate-free 2-plane bivector alignment $\langle R_{\text{op2}} \wedge R_{\text{op3}} \rangle$ systematically outperforms single-perturbation vector cosine $\cos(R_{\text{op2}}(x_i), R_{\text{op2}}(x_j))$ across Stage II:

| Layer | Single-Vector Pairwise `cos(R_op2)` | Oriented 2-Plane Bivector `cos(R_op2 ∧ R_op3)` | Cross-Operation `cos(R_op2, R_op3)` | 2-Perturbation Superposition Rel. Error |
|---|---:|---:|---:|---:|
| `L00` / `L04` | `-0.1111` / `+0.0102` | `-0.1010` / `+0.0086` | `+0.5690` / `+0.4182` | `0.0043` / `0.2552` |
| `L08` / `L12` | `+0.1938` / `+0.3314` | `+0.3894` / `+0.4016` | `+0.5117` / `+0.4206` | `0.4955` / `0.5621` |
| `L14` / `L16` | `+0.3302` / `+0.3370` | `+0.3598` / `+0.3831` | `+0.3098` / `+0.3027` | `0.5559` / `0.4795` |
| `L20` / `L24` | `+0.3040` / `+0.2647` | `+0.3765` / `+0.3796` | `+0.4472` / `+0.5460` | `0.5093` / `0.5574` |
| **`L26`** | `+0.2558` | **`+0.4558`** | `+0.4850` | `0.5707` |
| **`L29` / `L30`** | `+0.3876` / `+0.3746` | **`+0.5634` / `+0.5884`** | `+0.4818` / `+0.4998` | `0.6156` / `0.5798` |
| **`L32` / `L33` / `L34`** | `+0.3478 / +0.3133 / +0.3158` | **`+0.5359 / +0.5342 / +0.5173`** | `+0.5051 / +0.5249 / +0.5106` | `0.5690 / 0.5597 / 0.5630` |
