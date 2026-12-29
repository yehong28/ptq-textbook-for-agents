# MoQE | When the best choice changes after prefill

[Submission](https://openreview.net/pdf?id=xNF9f5ZszL#page=1) · [Rejected](https://openreview.net/forum?id=xNF9f5ZszL&noteId=4ugostYdfY) · 20 extracted pages

A router selects one frozen quantization of a common base model for a request. [Training](https://openreview.net/pdf?id=xNF9f5ZszL#page=5) needs all expert losses. [QQqJ](https://openreview.net/forum?id=xNF9f5ZszL&noteId=ciFWN6BUC0) asks for disagreement and failure cases. The [added proof](https://openreview.net/pdf?id=xNF9f5ZszL#page=14) minimizes an upper bound separately on each subset. The best informed choice can beat the best fixed one. A trained classifier can lose both on rare costly mistakes. In vision, [ResNet-50](https://openreview.net/pdf?id=xNF9f5ZszL#page=8) gains 78.01 − 77.09 = .92 accuracy points, about 68% of the 1.35-point opportunity against the [reported reference](https://openreview.net/pdf?id=xNF9f5ZszL#page=17). Check the label definition. Lowest cross-entropy and any correct top-one prediction can select different experts.

[sasr](https://openreview.net/forum?id=xNF9f5ZszL&noteId=NwjjAsmsUx) obtains [embedding parity, split assurances and downstream tests](https://openreview.net/forum?id=xNF9f5ZszL&noteId=LLDTt1EhPF). On Qwen-4B four-bit MMLU gains 2.3 points over the best expert, eight-bit gains .2. The eight-bit 0.6B GLUE result ties at 76.8. Also verify what the [full-sequence router](https://openreview.net/pdf?id=xNF9f5ZszL#page=4) can see for perplexity. Freeze it using the prefix alone and score only unseen continuation tokens. Holding out documents addresses a different leak.

[mBvS](https://openreview.net/forum?id=xNF9f5ZszL&noteId=r5ZOIwFGnb) triggers a [two-stage experiment](https://openreview.net/forum?id=xNF9f5ZszL&noteId=dkTB2sqiwq). Qwen-1.7B PPL improves 15.97 to 15.86 at eight bits and 20.44 to 20.38 at four. The authors say their switch requires rebuilding KV state. Test against a fixed router with identical expert count and a timed rebuild. [Table 11](https://openreview.net/pdf?id=xNF9f5ZszL#page=19) gives 154.20 ms routing and 312.54 ms loading against 11,606.4 ms Qwen-4B inference. [Table 5](https://openreview.net/pdf?id=xNF9f5ZszL#page=10) gives only 157.4 ms extra. At those component costs, an additive average implies about 1% switching. Request the actual trace. The [14B answer](https://openreview.net/forum?id=xNF9f5ZszL&noteId=Uh76qLRJf4) budgets 1,655 ms against 37,236. Neither ratio resolves [the chair's latency objection](https://openreview.net/forum?id=xNF9f5ZszL&noteId=yrjdCE5zgV). Only [one reviewer](https://openreview.net/forum?id=xNF9f5ZszL&noteId=XbMtnSeMrB) directly confirms satisfaction despite a [broader author claim](https://openreview.net/forum?id=xNF9f5ZszL&noteId=gSu0dWmlIS).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [QQqJ](https://openreview.net/forum?id=xNF9f5ZszL&noteId=ciFWN6BUC0) | 60 | substantive | Asks for disagreement and a homogeneous failure regime, prompts 14B results. No follow-up on the oracle assumption. |
| [sasr](https://openreview.net/forum?id=xNF9f5ZszL&noteId=NwjjAsmsUx) | 60 | substantive | Checks embedding parity and CPU residency. Concern about training labels blurs supervised learning and evaluation leakage. |
| [mBvS](https://openreview.net/forum?id=xNF9f5ZszL&noteId=r5ZOIwFGnb) | 70 | substantive | Separates scaling from clipping and predicts a change in preferred expert between phases. Brief satisfaction note does not evaluate switching cost. |

<!-- checked pages=1-20 reviews=all discussion=all -->
