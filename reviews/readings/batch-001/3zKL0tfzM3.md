# KLIQ — KL-Informed Low-Bit Quantization via Attention-Distribution-Aware Fisher-Kronecker Curvature

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=3zKL0tfzM3#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=3zKL0tfzM3) · [Chair](https://openreview.net/forum?id=3zKL0tfzM3&noteId=tyFUx2Tl39) · [Reject](https://openreview.net/forum?id=3zKL0tfzM3&noteId=UhN3VGmz6J)

## When a more accurate local model gives a worse approximation downstream

A small change to an attention score has different effects when the associated token already takes almost all attention and when two tokens compete. KLIQ weights scores by the categorical Fisher diagonal, p(1−p), averages over query positions and maps the result back to the query and key weights. This produces generally dense weight-space factors despite the diagonal approximation in score space (Eqs. 2–7, pp. 4–5). The solver inherits sequential error compensation from TurboBoA. It selects quantization parameters for queries first, then keys given the realized quantized queries (p. 6).

Two-bit results favor the combined procedure over TurboBoA on all four reported aggregate metrics across ten weight-only settings (Table 1, p. 8). The apparent explanation in Table 3 deserves much more care. On Llama-2-13B, WikiText perplexity is about 20,000 with the full Fisher and 10 with the diagonal. That spectacular gap proved fragile.

## What the reviews separated

- [F3ZD](https://openreview.net/forum?id=3zKL0tfzM3&noteId=BrU3ueMMBc) asked how the nonlinear search is solved, what reversing order changes and why discarding cross-terms helps. The [authors](https://openreview.net/forum?id=3zKL0tfzM3&noteId=M10jN3SKsb) describe finite grid search. Key-first actually wins MMLU on 3B and 8B. On 13B the collapse coincided with row ordering, also occurred in TurboBoA and disappeared with both orderings disabled. The full-Fisher rerun achieved 11.76. The suggested value-projection explanation remains tentative. The stronger result is on identical held-out perturbations across three smaller models. Before averaging, median full quadratic predictions were 103–107% of measured KL. After averaging, they fell to 51–64%. The diagonal medians after averaging were 79–128%. **Approximation quality depends on the next operation in the pipeline.**
- [kdek](https://openreview.net/forum?id=3zKL0tfzM3&noteId=a7v6FIOz9H) noticed that the first derivative of KL to the teacher need not vanish (Eq. 20, p. 13). The [authors clarify](https://openreview.net/forum?id=3zKL0tfzM3&noteId=yfW35Wwerw) that curvature measures movement from the current distribution, using full-precision Q/K weights on inputs from previously quantized layers. The separate grid search compares against the teacher. The unconstrained query correction loses the row factor (Eqs. 45–48, pp. 16–17). It reappears in discrete block propagation. With ordering matched, replacing curvature alone worsens 8B C4 perplexity from 25.10 to 26.18. Adding staged search and compensation brings it to 25.36 and 24.97. A three-run comparison favors staging over independent calibration in eight of twelve averaged comparisons.
- [g23q](https://openreview.net/forum?id=3zKL0tfzM3&noteId=QJ8T1MtoGs) sought scale, architecture, deployment and length tests. The [reply](https://openreview.net/forum?id=3zKL0tfzM3&noteId=TiSQGEr7Nw) adds a dense 32B model and two mixtures of experts with only targeted attention weights quantized. On the packed 8B model, peak memory drops from 15.20 to 3.98 GiB versus FP16, while throughput falls from 53.10 to 33.17 tokens/s. LongBench varied search length while holding the Fisher calibration at 2,048 tokens. The question about transfer of the curvature itself remains open.

## Transfer

[F3ZD maintained the rating](https://openreview.net/forum?id=3zKL0tfzM3&noteId=Ap1yLvWKwX) and predicted small gains at higher precision. The [authors defended](https://openreview.net/forum?id=3zKL0tfzM3&noteId=KoXNnIkcGj) the different objective and two-bit gains. Neither supplied the higher-bit test. The [chair](https://openreview.net/forum?id=3zKL0tfzM3&noteId=tyFUx2Tl39) found the central change insufficiently isolated. Retain the paired approximation diagnostic. Test both full and diagonal metrics before and after averaging on the same errors, and vary ordering separately before attributing a collapse to curvature.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [kdek](https://openreview.net/forum?id=3zKL0tfzM3&noteId=a7v6FIOz9H) | 70 | substantive | Identifies which KL has a zero first derivative and pinpoints the moving reference. The reply distinguishes two objectives. |
| [g23q](https://openreview.net/forum?id=3zKL0tfzM3&noteId=QJ8T1MtoGs) | 50 | substantive | Requests meaningful architecture and deployment coverage, with little evidence about how those particular tests were chosen. |
| [F3ZD](https://openreview.net/forum?id=3zKL0tfzM3&noteId=BrU3ueMMBc) | 70 | substantive | Questions cross-terms and update order and qualifies expected improvements at higher bit widths after the reply. The order comparison is falsifiable. |

<!-- checked pages=1-23 reviews=all discussion=all -->
