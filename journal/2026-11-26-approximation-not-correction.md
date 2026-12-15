# Approximating the computation, not correcting the answer

November 26, 2026, CT. Marcos restated what the technique does after a seat judged `io-influence-path-iter3` by how many answers came out right and proposed labelling steps by reading the answers' text.

## What Marcos clarified

The technique does not turn wrong answers into right answers. It moves the computation of the wrong answers toward the computation of the right answers. No equation or algorithm in it uses the output, because for the capabilities this is meant for the output is not known. The output enters once, when the original model's answers are sorted into the right group and the wrong group that supply the two computations. After that, a result is judged by whether the computation approximated the reference computation, not by whether the answers came out right.

Right answers are not right in every piece: they carry pieces of the wrong answers' computation. Approximating the right answers' computation therefore also approximates those pieces.

## What the computation shows (the seat's reading, for this page)

- A piece of computation that the two groups share equally cancels in the difference of their means. A piece that is more common in the right group than in the wrong group stays in it, and the edit pulls the wrong answers toward it, whether that piece is correct computation or a wrong piece some right answers carry.
- The current objective (November 18, `round-2-method.json`) asks for the recurring correct/wrong difference with observed within-correct variation discounted. `io_influence_path.py` builds its target as one scalar `sigma = 1 - C/G` times the full mean difference at each matrix: it discounts the size of the difference, not the directions in which the right answers disagree.
- Correction, same day: this page first said that discounting the right answers' variation removes a piece only some of them carry. That is half true. Along a direction where some right answers carry a piece, the discount keeps the share of right answers that differ from the wrong answers there. For a piece only some right answers carry and no wrong answer carries, it pulls less toward the piece. For a wrong piece every wrong answer carries and a fraction p of right answers also carry, it sheds less of it: the goal keeps p(2 − p) of the piece where the plain mean keeps p (0.51 against 0.30 at p = 0.3). One direction's numbers cannot tell the two cases apart. On the trained-on half, the part of the gap the discount gives up recurs across disjoint halves of the answers as well as the part it keeps, and the discount makes the two halves' targets agree less (median cosine 0.694 to 0.575, 68 of 69 matrices). Source: the independent review `records/retrospectives/2026-11-26-independent-io-influence-path-shared-gap-review.md`, Findings 2 and 3 and Appendix A.
- The trace page's 0-to-1 scale (`records/development/2026-11-24-trace-overlap-visuals/trace-lines.html`) is the same raw mean difference, so the approximation it shows includes those pieces too.

## Measured

How much of iter3's movement went along directions the right answers share and how much along directions where they disagree: 44% of the gap's energy lies where the 15 trained-on right answers disagree. The edit covered 51% of the shared part and 26% of the disagreeing part on the questions it trained on, and 63% and 68% on questions it never trained on. Most of those disagreeing directions are question-to-question variation that the wrong answers have too, so with 15 answers per group a wrong piece some right answers carry cannot be told apart from questions that differ (`records/development/2026-11-26-shared-vs-disagreeing-movement/README.md`).
