# The trace measure moves with the words, November 27, 2026 (CT)

Marcos, about 2 AM CT: the retrained model's trace on the iter3 page looks wrong; is the loss right?

**What is off.** 0a, the first attention matrix, was never written in iter3's lineage (0 changed values at every pass),
so its turn depends only on the tokens in the context. On the page, the retrained model's wrong answers on unseen
questions moved +0.630 of the way to the right answers at 0a, the same as the median of the edited matrices (+0.626).
On trained-on questions: +0.248 at 0a against +0.372.

**How much goes with the words** (`check.py`, from the page's data, `result.json`):
- Original model, all 60 answers: an answer's position at any matrix follows its position at 0a with a median
  correlation of 0.94 (quartiles 0.93 to 0.96). The right/wrong gap in these per-answer averages is mostly the
  difference in the words the two groups wrote, carried through the layers.
- Retrained model: each wrong answer's movement at a matrix follows its movement at 0a with a median correlation of
  0.93 on unseen questions and 0.91 on trained-on ones (0.95 and 0.94 with its mean movement over matrices 1 to 69).

**What it means.** The page and every evaluation number so far (after/before distance, "along", the shared/disagreeing
measurement, Half-0 J_nat used to pick passes) read the retrained model while it writes its own answers. Different
words change every matrix's average turn, edited or not, so these numbers mostly say the retrained model writes
differently: the output, seen through the trace. The training target has the same problem at its source: the gap it
asks for is an average over each answer's own words. From pass 2 on, the remaining gap is also measured on the model's
own new words. The arithmetic matches the declarations; the quantity is what carries the words.

**What would measure computation.** Give the original and the retrained model the same tokens and compare what each
matrix does to its input, step by step. 0a then cannot move, which is the control. A step-level map of "wrong-type"
steps started the same night was stopped for the same reason: a single step's turn is dominated by the token it is on.
