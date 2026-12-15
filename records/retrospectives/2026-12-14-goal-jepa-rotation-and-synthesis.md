# Stopping to Look at the Whole Picture: Our Goal, Five Weeks of Evidence, JEPA & Rotational Alignment, and Whether We Already Hold the Answer

**Date:** December 14, 2026 (7:40 PM CT)  
**Scope:** Whole-project synthesis pausing GPU runs to align our foundational goal (`Nov 7 → Dec 14, 2026`) with the late-2026 theoretical and empirical breakthroughs on Joint-Embedding Predictive Architectures (JEPA) and orthogonal rotation across internal representations.

---

## 1. One More Time, Plainly: What Are We Trying to Achieve?

From day one ([`2026-11-07-clarifications.md`](../../journal/2026-11-07-clarifications.md), [`2026-11-15-computation-not-state-values.md`](../../journal/2026-11-15-computation-not-state-values.md), [`2026-11-26-approximation-not-correction.md`](../../journal/2026-11-26-approximation-not-correction.md), [`2026-12-01-faraday-and-the-border-collie.md`](../../journal/2026-12-01-faraday-and-the-border-collie.md), [`2026-12-02-capability-relationships-and-faraday-observatory.md`](../../journal/2026-12-02-capability-relationships-and-faraday-observatory.md)), our goal has never been to "teach a model facts by next-token cross-entropy" or to chase right words on a benchmark:

1. **What we are fixing:** A trained neural network **already possesses many capabilities inside its weights** that succeed reliably in some phrasings/contexts and fail systematically in others. We want a general, principled method to **find where the recurring computational relationship of an existing capability diverges between successful and failing executions, and repair the weights directly** so the capability executes reliably across unseen inputs, surface wordings, and formats — while preserving what already works (`right` answers, related operations like friction/climb, and ordinary capabilities).
2. **Why tokens cannot be the training loss or stopping judge:** Token cross-entropy and output-text matching penalize surface phrasing and require knowing the ground-truth string in advance. For the open-ended reasoning capabilities this research targets, **computation itself must be the observable, the objective, and the stop signal** — tokens enter only once upfront to sort examples or feed controlled input probes.
3. **What "reliable" actually means:** A single standalone model file (native BF16 `.gguf`, zero runtime hooks, zero external donor model at inference time, zero prompt hints) whose internal transformations obey the capability's **input-to-output relationships** regardless of surface nuisance (`"block"` vs `"cart"`, short equation vs narrative conservation table, `runners` vs `volumes` vs `vessels`), and where repairs across multiple domains **compose without destroying one another**.

---

## 2. Evidence through December 14

[December 14 science correction](../../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost.

- On Old Cohort 60 the localized run got 11/15 originally wrong strict plus 13/15 originally right = **24/30 strict**; the four-operation audit gave 13+13 = **26/30**. Neither is the new Clean-60-v2 panel.
- Harmony v1 met 66/66 state criteria while greedy physics fell 7/30 → 0/30. That state criterion was insufficient. v6 P7 (selected) = **36.62%** closure, **0.0580** right drift, **19/30** Clean, **6/16** P2. P9 (terminal) = **37.82%**, **0.0578**, **16/30**, **8/16**. Drift fell **36.5%** from 0.0910, not to zero. v7 was prepared, not executed.
- X-Ray cosine **+0.0837** leaves 99.3% of energy orthogonal to one [+]−[−] embedding axis after friction removal; the cause is not identified as formatting. F1 was an edit: P2 C 4/4 but A 0/8, B 0/4 and Clean **1/30**.
- V1a Zero (τ=.05, scale=2) vs V1b Retain (.02, 1.5) changed dose too: Clean 17→16 and original-wrong 7→6, despite DNA 1→6. V1b replayed at 14 in Front A; V2 P2 13 originally, 12 in Q. At fixed settings, Retain−Zero before dose and rounding is τs P M⁻¹, not generally null on fit directions.
- KV producers are layers **13 and 14**. Historical bank comparisons sampled the first **16 prefixes**, maximum absolute float difference rounded to eight decimals (1e−8 reporting granularity). Not an all-prefix bit audit, a 0a test, or proof about diverging generations. Post-bank ordering is conditional on identical inputs.
- S4: fitting leak −69.7%/−81.5%, Tier A 7/8, Clean 21/30 [6/15/1], P2 12 raw → 13 adjusted /16 [8/5/1], Symbolic 7/24 [3/4/3].
- S5: −64.1%/−70.0%, Tier A 8/8, Clean **21/30 [5/16/2]** (11 originally right + 10 originally wrong), P2 **12 raw → 13 adjusted /16 [8/5/1]**, Symbolic **5/24 [3/2/3]**. Three of 538 tensors; 10,191,937 of 12,582,912 eligible BF16 entries changed (≈0.20% of 5.1B). The ≈0.16% figure belongs to S2a.
- C1b/C2: 9/13 tensors, including six O projections at 18,19,21,24,25,26. Both Clean 21/30 [7/14/0], P2 respectively 9/16 [7/2/2] and **6/16 [6/0/3]**. C3: six tensors, Clean 21/30 [5/16/2], P2 13/16 [8/5/1]. Removing 18,19,21 while changing order and parent does not isolate a relay.
- B1–B3 use labelled sites and polarities but not a vocabulary vector for the Symbolic tasks. B2 Clean 14/30 [5/9/2] accompanies P2 3 raw → 4/16 [4/0/5]. B3 **15/24 [6/9/0]** Symbolic = **6/12** both correct, with one M_time loss, Clean **11/30 [5/6/2]**, P2 **4/16 [4/0/5]**.
- B4 starts from S5 and uses physics constraints: Clean **18/30 [5/13/2]**, P2 **12/16 [8/4/1]**, Symbolic **11/24 [5/6/1]**, DNA **+2/−2**. Not a no-physics control.

## 3. Research analogies, not authenticated evidence for this model

These literature notes are hypotheses, not verification of the papers, an installed rotation or transfer.

Two landmark papers released during this exact window — **Balestriero & LeCun (October 29, 2026)** on JEPA internal representations and **Cheng, Liu, Yau & Ré / Stanford Hazy Research (November 25, 2026)** on rotational transfer between LLMs (alongside `LLM-JEPA` and `AP-JEPA`) — supply the exact external mathematical mirror to what we observed empirically:

### A. Balestriero & LeCun (`arXiv:2610.39302`, Oct 29, 2026) — *"Proving and Improving the Platonic Representation Hypothesis with JEPAs"*
1. **Theorem 1 & Proposition 1 (Platonic Convergence Up to One Orthogonal Rotation):**
   When encoders minimize a whitened internal-representation alignment loss $\mathcal{L}(f) = \mathbb{E}_{(z,z')\sim\pi}\|f(g(z)) - f(g(z'))\|^2 + \Omega(f)$ over positive pairs drawn from world states $(z,z')\sim\pi$, they recover the top $k$ eigenvectors of the normalized world-relation graph $\boldsymbol{K}_\pi = \boldsymbol{D}^{-1/2}\boldsymbol{\Pi}\boldsymbol{D}^{-1/2}$, **unique up to a single orthogonal rotation $\boldsymbol{Q}_m \in O(k)$** whenever there is an eigengap $\delta = \mu_k - \mu_{k+1} > 0$:
   $$f_m^\star(g_m(z)) = \boldsymbol{Q}_m h^\star(z), \qquad \min_{\boldsymbol{Q}\in O(k)} \mathbb{E}_p\|\Phi_1(z) - \boldsymbol{Q}\Phi_2(z)\|_2^2{}^{1/2} \le \frac{2\sqrt{2}}{\delta}\min\!\big(\sqrt{k}\|\boldsymbol{K}_{\pi_1}-\boldsymbol{K}_{\pi_2}\|_2,\|\boldsymbol{K}_{\pi_1}-\boldsymbol{K}_{\pi_2}\|_F\big).$$
2. **Theorem 3 ("Good-View" vs. "Bad-View" JEPA — Why Next-Token LLMs Bury Capabilities Inside Nuisance):**
   - Each observation $x = g_m(z, \nu)$ carries both the true underlying world/capability state $z$ and a **surface nuisance $\nu$** (word choice, syntax, template formatting, camera angle).
   - **Next-Token Prediction (standard LLM training) is mathematically a "bad-view JEPA":** because prefix and continuation come from *one single document*, they share the same surface nuisance $\nu$. Whenever nuisance autocorrelation outranks the $k$-th world eigenvalue, **the LLM allocates top representation directions to surface nuisance $\nu$ instead of world state $z$**, and *no rotation can align nuisance across views* (best-rotation error $\ge 2k(1 - \min_m \rho(f_m))$).
   - **A "good-view JEPA"** pairs two observations $(g(z,\nu), g(z',\nu'))$ with **independent nuisances $(\nu,\nu')$ that share only the world relation $(z,z')$** — stripping away surface wording so a **109M** text JEPA beats **72B** next-token LLMs (`Qwen2.5-72B`, `Llama-3-70B`) with **42× fewer training samples**.
3. **Companion JEPA works (`LLM-JEPA`, `arXiv:2509.14252`; `AP-JEPA: Breaking the Rotation Barrier`, 2026):**
   - `LLM-JEPA` (Huang, LeCun & Balestriero) shows that aligning two views of a task (e.g., natural-language prompt view and structured code/SQL view) directly in LLM latent space substantially improves reasoning (`GSM8K`, `Spider`) across Llama 3, Gemma 2, and OLMo while resisting overfitting.
   - `AP-JEPA` proves standard dense predictors absorb arbitrary rotations $O(k)$ (mixing latent factors across coordinates — the *"rotation barrier"*), and minimizing cross-talk aligns individual subspaces post-hoc ($R^2: 0.10 \to 0.81$).

### B. Cheng, Liu, Yau & Chris Ré (`Stanford Hazy Research`, Nov 25, 2026) — *"Plato's Key"*
1. **Closed-Form Orthogonal Procrustes Rotation Transfers Functional Representations Across Frozen LLMs:**
   Across `12` frozen base LLMs from `8` distinct families (`1.5B–27B`), fitting **one Orthogonal Procrustes rotation $\boldsymbol{R} \in O(d)$ plus one global scalar scale $s$** via thin SVD on `<5,000` shared facts:
   $$\hat{z}_B = \mu_B + s\,\boldsymbol{R}(z_A - \mu_A), \qquad \tilde{\boldsymbol{Z}}_B \tilde{\boldsymbol{Z}}_A^\top = \boldsymbol{U}\boldsymbol{\Sigma}\boldsymbol{V}^\top,\quad \boldsymbol{R} = \boldsymbol{U}\boldsymbol{V}^\top,\quad s = \frac{\|\tilde{\boldsymbol{Z}}_B\|_F}{\|\tilde{\boldsymbol{Z}}_A\|_F}$$
   lets Recipient LLM $B$ compute directly with Donor LLM $A$'s hidden state (`41%` median transfer vs `55%` self-swap ceiling = **`73%` retention across model families**; chains $A \to B \to C$ retain **`99%`** of direct $A \to C$ accuracy; `256` principal components retain `74%`).
2. **Rigid Rotation Beats Unconstrained Ridge & MLPs (`93%` of pairs), and `mKNN` Similarity $\neq$ Functional Use:**
   - Unconstrained ridge regression, whitened maps, and trained MLPs beat simple orthogonal rotation + global scale in **only `7%` of comparisons** — because non-orthogonal maps distort the recipient's coordinate geometry and overfit nuisance.
   - Picking layers by `mKNN` geometric similarity peaks in the first `5%` of depth and gives **`4.5%` functional transfer (`10×` worse!)** — exact external confirmation of our `Harmony v1` (`66/66` state proximity, `0/30` answers) and Astra's Dec 12 *"Same geometry, different use"* result.
3. **"Dark Memories" — Capabilities Already in the Weights That Fail Because of a Misaligned Key:**
   - **`56%` (`1,463 / 2,600`)** of factual misses are **dark memories**: the recipient LLM *already stores the answer in its weights* (verified under paraphrase or 3-shot prompt) and fails only because its prompt-built internal key misses its own stored memory.
   - Swapping in a **rotated donor key** unlocked **`18%` (`267 / 1,463`)** of dark memories with zero weight updates.
4. **Where *"Plato's Key"* Explicitly Stopped (Open Problems Named by the Authors):**
   - **Requires a live donor LLM + runtime activation-patching hook at inference time** (neither model's weights are repaired).
   - **Tested only on 1-hop factual recall in base models** — *multi-step reasoning*, *instruction-tuned (`-it`) models*, and *permanent weight-space repair* were all left open.

---

## 4. Open tests

A shared subspace would not itself identify a causal transport. The proposed design distinguishes left SO(256), SO(512), SO(256) per head at 23,24,25. A right input rotation is different. Norm preservation before rounding does not guarantee correct retrieval, commuting RMSNorm gain/epsilon, RoPE or BF16. Record rank per head; below full rank O(d) is unidentified, SO(d) can still have freedom if at least two directions are missing. Reject deficient fits for installation.

Obtain method-owner approval and a prospective declaration. Bind Stock, /6, S5, C2, B3, B4 and input hashes; split whole rosters, templates, history twins and squares before fitting axes or scales. Test fixed inputs with identity, shuffled matches, wrong-head, query-only and co-rotated-key-view controls. Compare additive, left, right and nulls at matched effective change and order. Audit every declared prefix after reload for finite bit-identical banks and 0a with a detectable upstream positive control. Use new independent disambiguated histories (mover × relation × ordinal), reporting all arms and uncertainty by roster. Reject the mechanism if a null matches it, gains vanish, or only the proxy improves. No protected-trace veto is added to canonical stopping.

Cross-model transfer additionally requires recipient-only and donor-shuffled controls, documented width bridge, tokenizer/model identities and independent recipient reload without hooks or donor. No such result or permanent installed rotation is demonstrated here.
