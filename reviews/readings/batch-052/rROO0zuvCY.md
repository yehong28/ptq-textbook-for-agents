# NashQuant | A recipe can contain a discovery even when a new parameterization adds no levels

[Manuscript](https://openreview.net/pdf?id=rROO0zuvCY#page=1) · [Rejected](https://openreview.net/forum?id=rROO0zuvCY&noteId=8QX3LGdimH) · 15 extracted pages. Used captions, text, axis labels and tables. No code or training traces independently inspected.

The stated contribution is a controlled study of two-bit weight training on open small checkpoints. [Their recipe](https://openreview.net/pdf?id=rROO0zuvCY#page=15) trains all parameters for 80,000 × 128 × 2,048 ≈ 20.97 billion token positions. It combines MSE initialization, learned step and floating offset, a centered half-integer grid, middle-tertile examples scored by the reference model, and a warmup-stable-decay schedule. [The main comparison](https://openreview.net/pdf?id=rROO0zuvCY#page=8) is per channel. [The grouped variant](https://openreview.net/pdf?id=rROO0zuvCY#page=9) is an extension. The setup lists 8B and BitDistiller without corresponding main results.

## Check what is actually new

[Tfoj](https://openreview.net/forum?id=rROO0zuvCY&noteId=9Kj3zytKy1) expects fine groups to help and sophisticated initialization to matter more in coarse groups. [Authors](https://openreview.net/forum?id=rROO0zuvCY&noteId=eO6fxkEcs1) stress that QAT can change initial errors. The distinction worth retaining is the **size** of an interaction. [Pages 5–6](https://openreview.net/pdf?id=rROO0zuvCY#page=5) report a 2.3 perplexity spread between initializations per channel and 0.1 at group 64. A useful follow-up predicts at what group size initialization stops paying for itself at a given update budget. Repeat with the same data order and charge for metadata. Two 16-bit parameters per 64 codes would cost another 0.5 bits per weight.

[dzaY](https://openreview.net/forum?id=rROO0zuvCY&noteId=745S8XWXpk) catches the [incomplete second stage](https://openreview.net/pdf?id=rROO0zuvCY#page=14) of the channel-wise EfficientQAT baseline. The [20k comparison](https://openreview.net/forum?id=rROO0zuvCY&noteId=fHS8rZ52gb) gives channel-wise 22.13/20.02/19.64 average perplexity for LSQ+/SEQ/ELSQ+ with common learning rate and MinMax initialization. These finite values complicate the claim that all components are required for stable training. The [grouped comparison](https://openreview.net/forum?id=rROO0zuvCY&noteId=GeBfby8ztn) changes some method labels, with SEQ 17.20 and NashQuant 17.00. Neither is a full factorial test.

**Make the two grids coincide.** For positive step s, put β₃ = β₅ − 1.5s in [Eq. 3](https://openreview.net/pdf?id=rROO0zuvCY#page=3). Its four outputs β₃ + s·{0,1,2,3} now coincide with [Eq. 5](https://openreview.net/pdf?id=rROO0zuvCY#page=4)'s β₅ + s·{−1.5,−0.5,0.5,1.5}. Interior decision thresholds also coincide away from ties. With free offsets and the stated small ε the forward function class is the same. The clipping derivatives can differ. So can optimizer dynamics because changing s at fixed β₃ moves a different grid than changing it at fixed β₅. Eq. 4 also drops the direct derivative through β = l when reporting the lower-endpoint gradient. Match the initial functions, compare the first step on identical data and then change only the gradient convention. Do not credit extra levels for faster optimization.

## What remains of the evidence

[8g34](https://openreview.net/forum?id=rROO0zuvCY&noteId=1LvGJCHDWW) suggests easy examples lack gradient and hard ones are noisy. [Authors](https://openreview.net/forum?id=rROO0zuvCY&noteId=2GUF3Sfh2x) take up this explanation. Teacher confidence alone does not determine the low-bit student's gradient. Split each difficulty band by teacher–student disagreement, match topics and lengths and check whether disagreement explains the ordering. [Group timing](https://openreview.net/forum?id=rROO0zuvCY&noteId=qwuZdeQ8aS) and [8B validation](https://openreview.net/forum?id=rROO0zuvCY&noteId=7d08trBPF0) remain open.

[1eic](https://openreview.net/forum?id=rROO0zuvCY&noteId=9Q4YfLUpbZ) separates originality of the survey question from novelty of the algorithm. [The defense](https://openreview.net/forum?id=rROO0zuvCY&noteId=kKZmIjyRmb) reframes the recipe as an empirical baseline. [The additional tests](https://openreview.net/forum?id=rROO0zuvCY&noteId=fMrJMeDdqn) give 1.67 versus 1.36 on GSM8K and 3.66 versus 2.44 on HumanEval. Report counts and uncertainty before treating a small improvement near the floor as generalization. Repeated results to dzaY are the same evidence. Check the prose against Table 2 as well. At 3B, the Wiki2 gap is 10.19 − 7.81 = 2.38 and C4 is 16.93 − 11.33 = 5.60. Page 9 reports 1.04 and 2.9.

The [authors' summary](https://openreview.net/forum?id=rROO0zuvCY&noteId=Eemeqtxy2D) emphasizes collective praise. The [chair's summary](https://openreview.net/forum?id=rROO0zuvCY&noteId=JmRzF8n0Ya) repeats dzaY's opening after stripping formatting and excerpts Tfoj's concerns. That shows which arguments reached the decision text. It supplies no independent replication. No reviewer follow-up appears. [Appendix A.5](https://openreview.net/pdf?id=rROO0zuvCY#page=14) describes assistance with the manuscript alone.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Tfoj](https://openreview.net/forum?id=rROO0zuvCY&noteId=9Kj3zytKy1) | 60 | mixed | Predicts the interaction from granularity and contrasts prior PTQ. Leaves open whether retraining erases initialization and leans on architecture popularity. |
| [dzaY](https://openreview.net/forum?id=rROO0zuvCY&noteId=745S8XWXpk) | 70 | substantive | Spots the incomplete baseline and asks for a crossed budget and granularity comparison. Some requests repeat existing ablations. Chair repetition adds no support. |
| [8g34](https://openreview.net/forum?id=rROO0zuvCY&noteId=1LvGJCHDWW) | 60 | substantive | Offers a gradient hypothesis at both ends of the data distribution and asks for group latency. Accepts extra levels and optimality too readily. |
| [1eic](https://openreview.net/forum?id=rROO0zuvCY&noteId=9Q4YfLUpbZ) | 60 | substantive | Distinguishes study originality from methodological novelty and asks for tests on tasks that could reorder methods. No follow-up on low absolute scores. |

<!-- checked pages=1-15 reviews=all discussion=all -->
