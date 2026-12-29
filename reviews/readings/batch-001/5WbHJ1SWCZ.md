# FidelityQ — Preserving Predictive Fidelity in Ultra-Low-Bit Language Model Quantization

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 13 author replies, 2 reviewer follow-ups, chair report and decision. Referenced revised tables and paired reruns are absent. OCR damages parts of pp. 2, 5 and 6

[Manuscript](https://openreview.net/pdf?id=5WbHJ1SWCZ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=5WbHJ1SWCZ) · [Chair](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=MdFGbG7bJO) · [Reject](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=DVCskmxhDv)

## A four-row ablation with only three active treatments

FidelityQ aims to combine two-bit scalar decoding with the predictive quality of richer codebooks. A random rotation shapes the weight distribution. Each row gets two positive magnitudes and their negatives. The half-sum and half-difference of these magnitudes are the coefficients for two signed dot products. This conversion is exact for **any** such mirrored pair. Its benefit is an execution format. The accuracy question concerns how the levels and codes are chosen (§3.2, pp. 4–5 and Proposition 3, pp. 16–17).

After assigning codes with sequential error compensation, the authors select complete sequences by the mean of their largest quarter of token divergences. They train only the magnitudes, with fixed codes and teacher plus corpus supervision (Algorithm 1 and Table 4, pp. 17–18). In Table 2 (p. 9), Llama-2-7B W2A16 WikiText perplexity is 9.56 with the base grid, 7.78 after level fitting and 7.11 after calibration. Calibration applied directly to the base grid scores 9.56. Why did that arm fail?

## The reviewer who changed part of their mind

[tvS3](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=fdHpV5sMsV) noticed that the illustrated uniform grid belongs to the same trainable family and asked which parameters moved. The [authors](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=LtFgfoIeBq) disclosed that the actual base used a different grid containing zero. **The calibration step had no trainable parameters in that arm.** In the [follow-up](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=lRlRQWzmwB), tvS3 withdrew the original explanation that range fitting alone drove the gain. The unchanged row still cannot establish a special interaction between the proposed initialization and training.

Three better tests emerged.

- [Matched training](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=NvP8KOwpu5) on an initially clipped uniform mirrored grid with the ratio subsequently free gives 58.01% mean seven-task accuracy against 58.00% for the proposed initialization. C4 ranges narrowly favor the proposed method. The much larger lead over per-row EfficientQAT answers a different question.
- [Changing calibration data](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=HG4SYnWPfC) from the five-source mix to C4 and FineWeb moves WikiText perplexity from 6.62 to 7.96, C4 from 9.53 to 9.41 and the task mean from 59.63 to 59.41. Useful transfer coexists with domain sensitivity. The [source breakdown](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=gFafCapanT) specifies training data. This is no evidence of test leakage.
- [Three-seed selection results](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=LtFgfoIeBq) show tiny whole-corpus differences compared with the gain on the worst 1% of held-out tokens in Figure 4 (p. 6). The reviewer requested paired differences, reconciliation of 1,024 versus 4,096 sequences and clarity on [analytic levels](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=CPuhs82QGn) versus the empirical fit in Eq. 3. The [closing note](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=rUqFnhQw1j) references additional paired results unavailable here.

## Deployment and novelty

[yBSp](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=KItkxFWrth) asked for [component attribution](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=3UiojT9Kn9), [Gaussian diagnostics and transform-inclusive timings](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=e8ArB5XTA7). Median distortions over sampled rows agree closely with the Gaussian reference. The A100 linear stack takes 4.23 versus 4.06 ms for uniform W2 at batch one, then 40.02 versus 50.86 at batch 128. The [reply](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=uTAf1L6T9M) correctly locates 6.86 in the EfficientQAT row (Table 10, p. 22). W2A4KV4 quality uses simulated activation and cache quantization. The kernel uses W2A16.

[krzj](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=MBco8UQ2KJ) challenged [novelty](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=ZCtNdoNKYI), selection variance and slow prefill. At 8K input plus 256 generated tokens the [new A100 test](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=cDyBzdX9Ja) reports 2.31 seconds versus FP16’s 3.34 and uniform W2’s 2.28. This also changes hardware and execution mode from Table 9. [krzj stayed weak accept](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=aXpiP3nvjQ). The [chair](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=MdFGbG7bJO) cited missing predecessors, unequal calibration and uncertain incremental gains. Keep the engineering result. In every component study verify that the proposed treatment actually changed parameters in every arm.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [krzj](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=MBco8UQ2KJ) | 60 | substantive | Returns to what would justify a higher score after responses on selection and prefill. Process detail remains limited. |
| [yBSp](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=KItkxFWrth) | 70 | substantive | Separates the Gaussian assumption from component attribution and asks for actual transform-inclusive time. The proposed diagnostics target distinct claims. |
| [tvS3](https://openreview.net/forum?id=5WbHJ1SWCZ&noteId=fdHpV5sMsV) | 80 | substantive | Tracks a grid discrepancy from the illustration through the authors’ clarification and narrows the remaining demand to reconciling the actual parameters. |

<!-- checked pages=1-23 reviews=all discussion=all -->
