# Editions · December 14, 2026

|Edition|What can be inspected|What is not included|
|---|---|---|
|Papers 1–3 (November 7–10)|Original historical PDFs; paper 2 retains its internal banner|Later cohorts and methods are not original claims|
|Paper 4 (November 18, November 21 consolidation)|Six SVG figures and supplied snapshot inputs|November 24 eight-figure manuscript remains held for human review|
|December 14 evidence|274 declarations, 194 top-level results, 17 packets, responses and supplied decisions|Weights, private inputs, full captures, operator services and new claims|
|Phase VI|Lean contracts and CPU fixtures|Installed rotation, new panel and cross-model transfer|

The [December science record](records/retrospectives/2026-12-14-science-erratum.md) supersedes earlier headline summaries. The historical apps are not the evidence ledger. The [review migration](REVIEW-MIGRATION.json) maps old names to public replacements. Release bytes are checked by MANIFEST.sha256; historical private digests do not authenticate rewritten public files.

## Public PDF digests

- [paper.pdf](reports/descent-trace-repair/paper.pdf) · `eb38737959d46f658eb405e682f657c5bb0f2e2c1fcb8c764b547367ba8c3878`
- [fixing-a-reasoning-mistake-by-editing-the-weights.pdf](reports/fixing-a-reasoning-mistake-by-editing-the-weights.pdf) · `a5761c87f7760d13cfe38d754fb8d0921460fc85f2a4b00ffd4bceb33d81e080`
- [how-the-path-edit-works.pdf](reports/how-the-path-edit-works.pdf) · `fced267c17a61c5da09fe9bb2b0fe4cabb618fbbd2a8542c4c64e38be76aacc2`
- [how-the-trace-derived-edit-works.pdf](reports/how-the-trace-derived-edit-works.pdf) · `10de7506371d4bc40f0c3dd255d450c60a949891513e5050e58870a9bda91410`

## December 15 software release · v2026.12.15-r4

The [component and rights inventory](THIRD-PARTY-NOTICES.md) identifies bundled resources. The [export provenance](EXPORT-PROVENANCE.json) binds this edition to the private source revision. The [historical audit](records/retrospectives/2026-12-15-round4-organization-and-showcase-audit.md) predates these fixes; it is not a score for this release.

Verified Round 3 reference configuration: Linux x86-64 on AMD Ryzen 7 9700X, Python 3.12.3, CPU PyTorch 2.10.0, NumPy 2.4.4, Matplotlib 3.10.8, Lean 4.36.0, Node 24.22.1 and Bun 1.4.3. The replay tier uses Python alone. The full release tier runs the CPU, proof and app suites, then reconciles 15,847 implementation bindings (14,836 Python and 1,011 other) and 26 source bindings from the declarations as separate multisets. The 591 tools references include 259 Python and 332 TypeScript entries. Two Python references name a private server. Missing or changed bytes are not matches. These counts exclude sidecar receipts and do not establish that a historical run can be repeated. CUDA and the private stream baseline are outside this public CPU tier. The optional interactive machine build has separate [setup requirements](apps/README.md).

**CPU dispatch matters.** On an Intel Xeon Platinum 8352V, default dispatch failed two existing checks: one FP32 gradient entry differed by 2.416e−6 against a 2e−6 absolute tolerance, and the vector norm and radius rounded differently at the √2 boundary. Limiting MKL to AVX2 cleared those examples but reversed a separate BF16 projection comparison (0.0002304 versus 0.00000419 absolute deviation). No assertion or threshold was changed. Use native dispatch on the reference AMD Linux host. Passing there does not establish numerical equivalence across CPUs.
