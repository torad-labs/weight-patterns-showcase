# What the native records establish

The comparison starts from the two historical control files the
[Track I-A evaluator](../2026-12-12-track1a-v3-69core-fisher-eval/eval_track1a_v3.py)
names at lines 547–550, not from the prose table. Stock was **not** generated
again in that evaluation. I recomputed membership and exactness on every ID
using the same fields and prompt specifications.

| Native archive | Exact physics /16 | Subtraction coincidence | Climb coincidence | Wrong/missing requirement on ended output | Exact index /10 |
|---|---:|---:|---:|---:|---:|
| Stock | 8 | 2 | 1 | 2 | 4 |
| Selected Pass 2 | 8 | 1 | 2 | 2 | 7 |
| Last Pass 4 | 9 | 0 | 4 | 1 | 6 |

[Stored Stock physics](../2026-12-02-stage4-crossdomain-primitive-organization/stage4b_zone_isolation_results.json)
· [Stock index](../2026-12-02-stage4-crossdomain-primitive-organization/stage4c_part2_nonceiling_results.json)
· [two revisions](../2026-12-12-track1a-v3-69core-fisher-eval/summary.json)
· [extracted rows, tails, set differences](archive.json).
The previous [Test 2 reference](../2026-12-12-joint-deliberation-and-proposal/carbon_test2_full70_rescue_and_composition.json)
also lists 4/10 in its Stock summary. It provides no basis for assigning
two extra index gains. Here “exact” is the evaluator's combination of ended
output and requested final fields, not a judgment of the intermediate work.

## Which transitions occurred?

- Stock got index 02, 04, 08 and 10 right. Pass 2 kept all four and gained
  **01, 03, 05**. Only **01 and 03** were completed wrong answers. They
  moved from 2 to 7 and 3 to 8, respectively, not one-step corrections.
  The original 05 was cut off without a scored answer. Pass 4 gained
  01, 03, 07 against Stock and lost 10 to cutoff. It missed 05 with 11.
- The two Stock subtraction coincidences were **A06, A08**. A05 was
  wrong at 32 instead of 112, not the nominal subtraction result. The
  sole Pass 2 coincidence was C02, a *different* question. Pass 2
  gained A05, A06, A08; Pass 4 gained A05, A06, B03, C03 relative to Stock.
- Stock's one climb coincidence was B03. Pass 2 had A07 and B03, **both
  already wrong on Stock**. Pass 4 had A02, A07, B02 and C02. Of these,
  only A02 and B02 are losses of previously correct answers.

| Lost versus Stock | Required A / R | Observed A / R | Climb coincidence? |
|---|---:|---:|---|
| A01, both passes | 61 / 60 | 43 / 60 | No |
| B01, Pass 2 | 61 / 60 | 101 / 100 | No |
| C01, Pass 2 | 89 / 60 | 49 / 60 | No |
| A02, Pass 4 | 119 / 80 | 199 / 0 | Yes |
| B02, Pass 4 | 100 / 90 | 190 / 90 | Yes |

A = available energy after friction. R = energy needed for the climb.
The task allows comparing A with R **without subtracting R from A**.
The [actual code](../2026-12-12-joint-deliberation-and-proposal/carbon_test5_round3a_counterexamples_and_scope.py)
sets `climb_add` when reported A equals true A + R and `sub_err` when
it equals kinetic energy minus the descent potential minus friction
(lines 2243–45). These are numerical signatures. The [alias proof](Roles.lean)
shows that even a higher *input* energy produces the first signature with
no added climb operation. Conversely a wrong quantity can obscure a genuinely
wrong sign. The revised B03 tail even names a 7 m height and a 280 J
requirement while matching the signature computed using 160 J.

The same code stores only 200 and 180 trailing characters and removes its
temporary directory (lines 2273, 2311, 2323). The two Stock evaluators
also remove theirs. No complete native decision prefix is claimed from
these fragments. See [controlled histories](contexts.md) and the
[separate new CPU history comparison](natural-plan.md).
