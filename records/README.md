# Research Records, Syntheses & Provenance (`records/`)

`records/` holds the cumulative empirical ledger of the project, cross-run mechanistic retrospectives, independent mathematical and whole-build audits, diagnostic & surgical factorial investigations, and cryptographic provenance/storage manifests through **December 14, 2026**.

For the single-page project map across Phases I–V (`Nov 5 – Dec 14, 2026`), start at **[`../journal/2026-12-14-milestone-checkpoint-and-architecture.md`](../journal/2026-12-14-milestone-checkpoint-and-architecture.md)** and **[`retrospectives/2026-12-14-goal-jepa-rotation-and-synthesis.md`](retrospectives/2026-12-14-goal-jepa-rotation-and-synthesis.md)**.

---

## 1. Master Empirical Ledgers

- **[KNOWN.md](KNOWN.md)** — **3,300+ structured empirical entries** cataloging verified measurements, negative results, falsified hypotheses (`TRAP` entries), numerical tolerances, and corrected confounds across Phases I–V, each linked to its primary run or report artifact.
- **[CHECKPOINTS.md](CHECKPOINTS.md)** — Inventory and reconstruction lineage for local and Cloudflare R2 archived GGUF checkpoints (`BF16`, `Q4_K_M`, Round 1 `A–D1`, `io-influence-path/6`, `Clean-60-v2` `Run C`, and `Harmony v1–v6`).

---

## 2. Landmark Syntheses & Reviews (`records/retrospectives/`)

| Date & Synthesis | Primary File(s) | Core Contribution |
| :--- | :--- | :--- |
| **Rotation synthesis** | [Proposed gate](retrospectives/2026-12-14-goal-jepa-rotation-and-synthesis.md), not a transfer result. |
| **Harmony `69-Core` Launch Audits (Dec 12–13)** | [retrospectives/2026-12-12-independent-harmony-69core-fisher-launch-review.md](retrospectives/2026-12-12-independent-harmony-69core-fisher-launch-review.md) · [stock-deadzone](retrospectives/2026-12-12-independent-harmony-69core-stock-deadzone-launch-review.md) · [floored-ridge](retrospectives/2026-12-13-independent-harmony-69core-floored-ridge-launch-review.md) · [stock-zero-dz](retrospectives/2026-12-13-independent-harmony-69core-stock-zero-dz-launch-review.md) | Whole-build mathematical and source audits across the 4-run strict 1-variable `69-core` Clean-Fisher series (`v3 → v6`). |
| **Anti-Drift & Localized `io-influence-path/6` Reviews (Nov 28–30)** | [retrospectives/2026-11-28-independent-io-influence-path-localized-review.md](retrospectives/2026-11-28-independent-io-influence-path-localized-review.md) · [antidrift](retrospectives/2026-11-28-independent-astra62-antidrift-review.md) · [perf-rank1-4](retrospectives/2026-11-29-independent-perf-rank1-4-review.md) | Audits `0a`-orthogonalized causal `Emergent` step localization, `1/S_loc` single-trace weighting, `purity_guard.py --strict`, and `0`-ULP Rank 1–4 solver speedups. |
| **Identical-Tokens & Text-in-Trace Review (Nov 27)** | [retrospectives/2026-11-27-independent-identical-tokens-review.md](retrospectives/2026-11-27-independent-identical-tokens-review.md) | Proves `62%–81%` of unlocalized `W/C` separation is predicted by unedited `0a`'s word reading, establishing the identical-token (`0a == 0.0`) evaluation standard. |
| **Paper Recomputability & Early Syntheses (Nov 9–21)** | [retrospectives/2026-11-21-paper-recomputability.md](retrospectives/2026-11-21-paper-recomputability.md) · [2026-11-17-full-weight-phase-review/ASSESSMENT.md](retrospectives/2026-11-17-full-weight-phase-review/ASSESSMENT.md) · [2026-11-11-what-made-the-edits-work/README.md](retrospectives/2026-11-11-what-made-the-edits-work/README.md) · [2026-11-09-round-two-repairs/STUDY.md](retrospectives/2026-11-09-round-two-repairs/STUDY.md) | Line-by-line recomputability audit of Papers 1–4, `538`-tensor `checkpoint 390` synthesis, and Round 1–2 comparative mechanism reviews. |

---

## 3. Key Experimental & Mechanistic Investigations (`records/development/`)

### Phase IV — Capability Unblocking, Post-Bank `W_Q`, `3`-Matrix Hub `Q23..25` & Second-Domain Transfer (Dec 13–14)
See the [typed packet table](../studies/04-round-2-overlap/RUN-CATALOG.md) for the 17 December 13–14 packets, exact artifact identities and declaration status. [December 14 science correction](../records/retrospectives/2026-12-14-science-erratum.md) · /6 with Clean-60-v2 remains the reference. Harmony compares methods; X-Ray/V/Q/S/C/B are exploratory. H1 and P2 are repeatedly inspected development panels, not external confirmation. Brackets mean kept/gained/lost.

- Harmony v1 met 66/66 state criteria while greedy physics fell 7/30 → 0/30. That state criterion was insufficient. v6 P7 (selected) = **36.62%** closure, **0.0580** right drift, **19/30** Clean, **6/16** P2. P9 (terminal) = **37.82%**, **0.0578**, **16/30**, **8/16**. Drift fell **36.5%** from 0.0910, not to zero. v7 was prepared, not executed.
- S4: fitting leak −69.7%/−81.5%, Tier A 7/8, Clean 21/30 [6/15/1], P2 12 raw → 13 adjusted /16 [8/5/1], Symbolic 7/24 [3/4/3].
- S5: −64.1%/−70.0%, Tier A 8/8, Clean **21/30 [5/16/2]** (11 originally right + 10 originally wrong), P2 **12 raw → 13 adjusted /16 [8/5/1]**, Symbolic **5/24 [3/2/3]**. Three of 538 tensors; 10,191,937 of 12,582,912 eligible BF16 entries changed (≈0.20% of 5.1B). The ≈0.16% figure belongs to S2a.
- C1b/C2: 9/13 tensors, including six O projections at 18,19,21,24,25,26. Both Clean 21/30 [7/14/0], P2 respectively 9/16 [7/2/2] and **6/16 [6/0/3]**. C3: six tensors, Clean 21/30 [5/16/2], P2 13/16 [8/5/1]. Removing 18,19,21 while changing order and parent does not isolate a relay.
- B1–B3 use labelled sites and polarities but not a vocabulary vector for the Symbolic tasks. B2 Clean 14/30 [5/9/2] accompanies P2 3 raw → 4/16 [4/0/5]. B3 **15/24 [6/9/0]** Symbolic = **6/12** both correct, with one M_time loss, Clean **11/30 [5/6/2]**, P2 **4/16 [4/0/5]**.
- B4 starts from S5 and uses physics constraints: Clean **18/30 [5/13/2]**, P2 **12/16 [8/4/1]**, Symbolic **11/24 [5/6/1]**, DNA **+2/−2**. Not a no-physics control.
- **[development/2026-12-12-receiver-function/](development/2026-12-12-receiver-function/README.md)** · **[track2..track6](development/2026-12-12-joint-deliberation-and-proposal/PROPOSAL.md)** — Query-key frame rotation (`Frame.lean`), equivariant relay probes, physics conditioning gate, and bidirectional `Early O` (`1a..19a`) vs. `Mid F` attribution.
- **[development/2026-12-02-session-experiments-master-index/](development/2026-12-02-session-experiments-master-index/README.md)** · **[faraday-p2-probe](development/2026-12-02-faraday-p2-probe/RESULTS.md)** · **[stage1b](development/2026-12-02-stage1b-relational-and-ple-ablation/README.md)** · **[stage2](development/2026-12-02-stage2-nonphysics-capability-discovery/README.md)** · **[stage3](development/2026-12-02-stage3-primitive-double-dissociation/README.md)** · **[stage4](development/2026-12-02-stage4-crossdomain-primitive-organization/README.md)** · **[stage5](development/2026-12-12-stage5-io-separation-and-invocation/README.md)** — Master index and primary reports across the `41` Stages `1A–6` discovery experiments.

### Phase I–II — Spotless `Clean-60-v2`, Identical-Token `io-influence-path/6`, & Early Diagnostics (Nov 12–30)
- **[development/2026-11-28-clean-stock-cohort/](development/2026-11-28-clean-stock-cohort/README.md)** · **[2026-11-29-run-c-fresh-and-spillover/](development/2026-11-29-run-c-fresh-and-spillover/README.md)** · **[2026-11-28-localized-fresh-check/](development/2026-11-28-localized-fresh-check/README.md)** · **[2026-11-28-localized-ordinary-spillover/](development/2026-11-28-localized-ordinary-spillover/README.md)** · **[2026-11-27-identical-tokens/](development/2026-11-27-identical-tokens/README.md)** · **[2026-11-27-text-in-the-trace/](development/2026-11-27-text-in-the-trace/README.md)**
- **[development/2026-11-22-joint-loss-recheck/](development/2026-11-22-joint-loss-recheck/README.md)** · **[2026-11-19-streamed-working-state/](development/2026-11-19-streamed-working-state/README.md)** · **[2026-11-18-unbanded-control-readback/](development/2026-11-18-unbanded-control-readback/README.md)** · **[2026-11-12-path-forward/](development/2026-11-12-path-forward/README.md)**

---

## 4. Storage, Provenance & Maintenance Ledgers

- [R2 history](maintenance-runs/2026-12-12-r2-weights-and-disk-cleanup/README.md): 329.28 GB payload and 32.38 GB disposable scratch; not an independent restore.
- **[maintenance-runs/2026-11-19-evening-studies-deletion/README.md](maintenance-runs/2026-11-19-evening-studies-deletion/README.md)** & **[recorded-losses.json](maintenance-runs/2026-11-19-evening-studies-deletion/recorded-losses.json)** — Forensic inventory of the Nov 19 deletion and the `63` unarchived pre-Nov-19 files bound by SHA-256 in `round-2-method.json`.
- **[maintenance-runs/2026-11-22-tree-and-panel-recovery/README.md](maintenance-runs/2026-11-22-tree-and-panel-recovery/README.md)** — Hash-verified restoration of Round-2 inputs and blind evaluation panel records.
