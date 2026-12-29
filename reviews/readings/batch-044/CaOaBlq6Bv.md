# Towards Multiplier-Free Transformers with Stochastic Attention

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix G. Separate prompting logistics referenced on p. 7 and external code were outside the extracted manuscript | Reviews: 4/4 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · CaOaBlq6Bv](https://openreview.net/pdf?id=CaOaBlq6Bv) · [Reject](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=97DnvuvF6d)

## What is actually removed

SANTA replaces attention's probability-times-value product at inference. It still computes scores and obtains a probability distribution. [Definition 3.1 and Propositions 3.3–3.4](https://openreview.net/pdf?id=CaOaBlq6Bv#page=3) draw S key indices with replacement and average their value rows. Conditional on that row of probabilities and those values, the expectation is exact and the covariance is the value covariance divided by S. This leaves open the behavior after nonlinear layers and repeated generation. [Section 3.3](https://openreview.net/pdf?id=CaOaBlq6Bv#page=5) partitions the cumulative probability axis into equal intervals. Independent draws within intervals remove between-interval variation by [Theorem B.1](https://openreview.net/pdf?id=CaOaBlq6Bv#page=13). Reusing one offset for all intervals preserves unbiasedness but forfeits that general variance guarantee.

The distinction matters in small budgets. On Llama GSM8K at S = 64, [Table 2](https://openreview.net/pdf?id=CaOaBlq6Bv#page=6) gives 63.63 for independent unstratified sampling, 74.43 for independent stratification and 76.42 for a common offset. Weighted top-64 gets 76.12 and full attention 78.06. [Table 4](https://openreview.net/pdf?id=CaOaBlq6Bv#page=8) shows 69.40 versus 64.20 for systematic sampling and top-256 on 8k multi-hop QA, with individual bootstrap intervals of about four points on each. Use paired differences before claiming a reliable advantage.

## Which objections matter?

- [2czp](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=1cdj6WljDq) supplies the missing control. Take the largest k scores and **average those values uniformly**. This also avoids value multiplies, separating the gain from selecting a sparse set from the gain from stochastic selection. The reviewer further asks about categorical sampling versus partial sorting and whether either needs to write full probabilities to memory. [The authors accept both requests](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=IQvdUnHA4G) without results. A conditional willingness to raise the score records no actual change.
- [X3US](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=nihS9J2D9T) asks for GPU or FPGA energy, FlashAttention and kernelized baselines, or explicit accelerator requirements. [The reply](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=ptRncRWvWY) anticipates savings on value reads and addition-specialized hardware. It offers no measurements. The reviewer's summary itself overextends the construction to a completely multiplier-free system.
- [r9EV](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=ow8tzdQGT5) challenges novelty relative to earlier Monte Carlo attention and asks for an actual ternary combination, costs of duplicate samples, selection expense and perplexity. [The authors](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=aIdjKLY4mT) locate the contribution specifically after softmax and defer benchmarking. [Table 5](https://openreview.net/pdf?id=CaOaBlq6Bv#page=9) finds 61.6 distinct keys with 256 systematic draws, averaged for just the final prefill query. This is a count of distinct indices. Cache transactions depend on reuse, layout and gather implementation.
- [51as](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=AfArMr7AjQ) interprets the one-hot example as exact multiplication by repeated addition and doubts readability. [The reply](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=SfmfANVr8s) correctly distinguishes drawing indices from materializing those matrices. The report speculates about translation. [Appendix F](https://openreview.net/pdf?id=CaOaBlq6Bv#page=16) discloses LLM polishing by the authors, with no confirmation of translation. The [chair](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=6UgbKUGL9y) credits clarification but retains the hardware and uniform-baseline objections in the [rejection](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=97DnvuvF6d). The inferred change to 51as's score is conjectural.

## What survives

Use [Appendices C–D](https://openreview.net/pdf?id=CaOaBlq6Bv#page=14) as an inexpensive diagnostic. Set one layer at a time to a single sample. The fragile region is the first layer in Llama and middle layers in DeepSeek. [Table 6](https://openreview.net/pdf?id=CaOaBlq6Bv#page=15) then reallocates 224 total samples on DeepSeek and raises GSM8K from 52.46 to 66.06. The learned schedule can use non-powers of two, so the bit-shift optimization needs separate accounting.

Benchmark dense fused attention, weighted and uniform top-k, and stratified sampling against the same quality floor. Include score production, probability scans, random draws, gathers, normalization and realized answer length. The [fivefold arithmetic estimate](https://openreview.net/pdf?id=CaOaBlq6Bv#page=6) prices only selected operations. It cannot establish energy per completed answer.

## Recovered supplement

The [separate supplement, pp. 1–4](https://openreview.net/attachment?id=CaOaBlq6Bv&name=supplementary_material#page=1) specifies different answer parsers even on the same task. In Table S4, taking the first A–D character case-insensitively from a last line such as “Answer B” can return A. Regrade a stratified set of outputs blindly before interpreting small differences. Holding the parser fixed across systems controls its specification. It leaves room for one system to produce more nonconforming answers.

Page 3 narrows the systems claim further. The reference top-k code actually runs the **dense** value multiply after masking. The SANTA reference tiles both queries and draws. The operation tally omits both zero multiplies and extra tile divisions, and the authors disclaim latency and memory claims. Page 4 describes about 1,000 GPU-hours to learn the layer schedule. Separate the one-time search bill from inference and give the number of answers required to recover it. This supplement is outside the archived page count.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 2czp](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=1cdj6WljDq) | 70 | substantive | Designs an equally multiplication-free control and asks about fused selection. Gives a conditional criterion but no observed update. |
| [Reviewer X3US](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=nihS9J2D9T) | 60 | mixed | Asks what hardware primitives could make sparse access worthwhile. Its summary overlooks the untouched score path. |
| [Reviewer r9EV](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=ow8tzdQGT5) | 70 | substantive | Connects the unique-key statistic to measurable reuse, prior Monte Carlo attention and untested ternary compatibility. No independent runtime result. |
| [Reviewer 51as](https://openreview.net/forum?id=CaOaBlq6Bv&noteId=AfArMr7AjQ) | 50 | misplaced | Several specific notation questions reveal the one-hot misunderstanding. That misunderstanding and speculation about translation do not establish report provenance. |

<!-- checked pages=1-16 reviews=all discussion=all -->
