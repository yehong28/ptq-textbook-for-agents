# ShamAN-Q — Shampoo Augmented NanoQuant for Sub-1-bit LLM Weights

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=SI6gzRExOb#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=SI6gzRExOb) · [Chair](https://openreview.net/forum?id=SI6gzRExOb&noteId=txXzRr4YYb) · [Accept](https://openreview.net/forum?id=SI6gzRExOb&noteId=eH5VgZHy1D)

## Which part of the reconstruction objective deserves trust?

At sub-bit budgets, NanoQuant stores two low-rank sign matrices with FP16 scale vectors. A layer costs (rank + 16) × (rows + columns) bits (p. 3). ShamAN-Q keeps that format and Euclidean penalties on the discrete projection but changes how it scores errors in the continuous fit. Two dense statistics weight errors on the input and output sides. Alternating factor updates become Sylvester equations solved in a joint eigenbasis (Eqs. 12–16, p. 7). A second intervention redistributes rank at matched total bits, adding a depth preference to measured sensitivity (pp. 6, 12–13).

The final objective departs from the initial Kronecker fit. It replaces the input factor with a current unweighted second moment and softens eigenvalue ratios with square roots. At roughly one bit, 1.7B with uniform ranks improves from 18.76 reproduced NanoQuant perplexity to 16.72 (Table 4, p. 9). The offline cost is material. Table 3 takes 4B from 2.5 to 4.5 hours.

## A reversal that clarifies what the method optimizes

[LSX8](https://openreview.net/forum?id=SI6gzRExOb&noteId=tjJWHJYaRK) wants the technical description organized around questions and asks whether tempering helps more as reconstruction gets harder. [The sweep](https://openreview.net/forum?id=SI6gzRExOb&noteId=COTZu0gPrs) shows worse error under the original metric and better perplexity at all six bit budgets. Perplexity gains grow from 0.51 at 1.3 bits to 2.03 at 0.55, then shrink to 1.10 at 0.4. This challenges the original metric’s sufficiency. It leaves open whether curvature estimation or cross-layer interactions cause the mismatch. The depth experiment shows similar uniform-rank reconstruction errors but a much larger late-block perplexity increment. Treat the refresh sweep cautiously. Its stated default of 20 outer iterations differs from nine blocks for 4B on p. 12. [Presentation changes](https://openreview.net/forum?id=SI6gzRExOb&noteId=sq0D0xKO9C) also satisfy [LSX8](https://openreview.net/forum?id=SI6gzRExOb&noteId=Fe8Di7dEEr).

[zpW5](https://openreview.net/forum?id=SI6gzRExOb&noteId=kPlKkolmpN) asks for seed spread, separation of published and reproduced baselines, and one-at-a-time deletions. At 14B Table 1 (p. 8) beats published perplexity by 0.01 and reproduced by 0.58. The [three-seed mean](https://openreview.net/forum?id=SI6gzRExOb&noteId=jjkJG7wCai) of 11.119 trails the published 10.92. At 1.7B removing tempering costs 1.23 perplexity, versus 0.08 for removing refresh. This experiment uses nonuniform ranks. [zpW5](https://openreview.net/forum?id=SI6gzRExOb&noteId=6KA7Z5Opnl) remains positive.

[Xhz5](https://openreview.net/forum?id=SI6gzRExOb&noteId=kFMah7Lpr5) asks about diagonal equivalence, singular Fisher matrices, controlled geometry and decode cost. The [reply](https://openreview.net/forum?id=SI6gzRExOb&noteId=oA8jGXbldd) limits the diagonal correspondence to the fresh input statistic and invokes likelihood for singular data. Sample count alone cannot guarantee full rank. Diagonal, input-only dense and two-sided dense give 13.792, 13.955 and 13.700 perplexity at 4B. The last advantage over diagonal needs paired repeats. [Measured A100 throughput](https://openreview.net/forum?id=SI6gzRExOb&noteId=1xApxZPVJg) varies from −2.5% to +0.9% versus uniform ranks.

## A better format implementation can still lose the task

[Xhz5](https://openreview.net/forum?id=SI6gzRExOb&noteId=inDb8Enx5X) maintains weak rejection and asks for generation. [GSM8K](https://openreview.net/forum?id=SI6gzRExOb&noteId=hEigxOSgTX) strict scores at 8B drop from 82% BF16 to zero for both near-one-bit methods. The reply reports no 8B 0.55-bit checkpoint despite Table 1 giving that cell. [Conversation checks](https://openreview.net/forum?id=SI6gzRExOb&noteId=Bua6i331Ly) at 32B retain constraints in 19/20 BF16, 12/20 ShamAN-Q and 7/20 NanoQuant cases. Human ratings remain unfinished. The [chair](https://openreview.net/forum?id=SI6gzRExOb&noteId=txXzRr4YYb) recommends [acceptance](https://openreview.net/forum?id=SI6gzRExOb&noteId=eH5VgZHy1D) despite novelty and scaling concerns. Give both comparisons whenever the baseline itself risks losing a capability. Measure progress within the format and report what remains relative to the original model.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [LSX8](https://openreview.net/forum?id=SI6gzRExOb&noteId=tjJWHJYaRK) | 70 | substantive | Makes a directional prediction about tempering under harder reconstruction and follows up on the resulting evidence. |
| [zpW5](https://openreview.net/forum?id=SI6gzRExOb&noteId=kPlKkolmpN) | 70 | substantive | Separates two reference sources for the margin and requests the run variation and deletion checks together. |
| [Xhz5](https://openreview.net/forum?id=SI6gzRExOb&noteId=kFMah7Lpr5) | 70 | substantive | Tests the scope of a diagonal equivalence, then identifies what remains open at the lowest rates. |

<!-- checked pages=1-16 reviews=all discussion=all -->
