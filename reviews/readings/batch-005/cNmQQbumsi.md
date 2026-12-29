# Quantization for Reasoning Preservation in Small LLMs

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: two reviewer follow-ups, chair report and decision. No archived author reply.

[Manuscript](https://openreview.net/pdf?id=cNmQQbumsi#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=cNmQQbumsi) · [Chair](https://openreview.net/forum?id=cNmQQbumsi&noteId=pg5Xn7io7y) · [Reject](https://openreview.net/forum?id=cNmQQbumsi&noteId=0kyNU4zzKE)

## Does a sensitive component perform reasoning?

LLM-QRP profiles a model on chain-of-thought tokens before deciding where to spend extra weight bits. One signal measures how intermediate predictions align with the final distribution, the other the absolute change in entropy across a subcomponent. The first principal component of the standardized signals feeds a knapsack problem (pp. 3–6). A large entropy change could accompany confident completion of a fixed phrase. Whether it locates arithmetic operations needs a separate test.

There is a mathematical reason to check the simpler rules. With two standardized features the covariance matrix has equal diagonal entries. For nonzero correlation the leading component gives the two features **equal absolute weights**. Their relative sign depends on the correlation, and the overall direction still requires a convention. Maximizing variance alone cannot guarantee a ranking of reasoning importance. This observation applies to §3.3 as written. Algorithm 1 (p. 13) omits explicit standardization and uses seven projections per layer where §3.3 uses two observations per layer. The two accounts also differ on the available bit widths and whether the objective uses raw bits or a nonlinear fidelity function.

## The informative result is an asymmetric ranking

[ke83](https://openreview.net/forum?id=cNmQQbumsi&noteId=lFPp9uuUWq) points to Table 3 (p. 15). Quantize only one fifth of SmolLM2-135M components to four bits. Choosing the highest entropy changes retains 93.2% of the BF16 answer-likelihood score. Choosing the lowest retains 96.3%, exactly the displayed random mean. The combined score’s bottom fifth reaches 95.1%. The evidence is stronger for avoiding a vulnerable set than for finding an exceptionally safe one. On Qwen2.5-0.5B the selective variants all retain 98.2–98.5%. The uniform four-bit row is 82.5%, contradicting the above-97% description on p. 8.

[Hxy8](https://openreview.net/forum?id=cNmQQbumsi&noteId=hWKyQl1B1P) questions scale and unmatched storage. The main QRP rows use 7.76 and 7.88 bits despite §4 describing 3–4 bit budgets. At 103.0 MB SmolLM2’s GSM8K score of 0.1996 edges SmoothQuant’s 0.1991 at 106.2 MB (Table 1, p. 7). On LFM2, SpQR at 102.6 MB scores 0.3984 against QRP’s 0.3927 at 146.1 MB (Table 2, p. 14). No matched frontier, uncertainty on these differences or larger-model extrapolation follows.

## Change the task until there is a capability to lose

[vN96](https://openreview.net/forum?id=cNmQQbumsi&noteId=878lgIBUzc) asks for stronger mixed-precision controls, alternate calibration data and a simpler task with nonzero generated accuracy. Page 6 acknowledges near-zero GSM8K exact match. Tables 1–2 use exponentiated negative loss on reference answers. Even perfect retention of that statistic leaves self-generated solutions untested. The [chair](https://openreview.net/forum?id=cNmQQbumsi&noteId=pg5Xn7io7y) makes this mismatch decisive in rejection. Both [vN96](https://openreview.net/forum?id=cNmQQbumsi&noteId=LyXASfHcRa) and [ke83](https://openreview.net/forum?id=cNmQQbumsi&noteId=pyN6Sh19g4) explicitly maintained their ratings without a rebuttal.

A useful next experiment pairs solvable multi-step questions with matched single-step or completion tasks. Hold the quantized parameter count constant. Compare entropy, fused and random selections by the probability of losing a previously correct solution, and separately count newly correct solutions. Only a differential effect on the multi-step task would distinguish reasoning sensitivity from general predictive sensitivity.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ke83](https://openreview.net/forum?id=cNmQQbumsi&noteId=lFPp9uuUWq) | 70 | substantive | Finds the entropy-only comparison that challenges the fused score in Table 3. The no-rebuttal acknowledgment adds little. |
| [vN96](https://openreview.net/forum?id=cNmQQbumsi&noteId=878lgIBUzc) | 60 | substantive | Asks for a task above the generation floor and alternative calibration data. No reply available to assess engagement. |
| [Hxy8](https://openreview.net/forum?id=cNmQQbumsi&noteId=hWKyQl1B1P) | 60 | mixed | Identifies the storage mismatch. The claim that small-model evidence has little value is broader than the comparison establishes. |

<!-- checked pages=1-15 reviews=all discussion=all -->
