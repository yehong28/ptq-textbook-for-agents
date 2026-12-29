# COTQuant — Cross-Modal Orthogonal Transform for Large Vision-Language Model Quantization

Coverage | Paper: pp. 1–16, all extracted text including references | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · CBPEC3Kbtv](https://openreview.net/pdf?id=CBPEC3Kbtv) · [Reject](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=OEJJ9A90KL)

## Why overlap might matter

Text and image token outliers can share a channel. Treat the modalities independently and the same channel may occupy two positions in a plan for redistributing the peaks. [Equations 5–14, pp. 4–5](https://openreview.net/pdf?id=CBPEC3Kbtv#page=4) select the top C/B channels per modality for B-wide blocks, schedule shared channels singly and pair the remaining text and visual channels. They learn an orthogonal matrix on the union of the two sets by softening peak estimates for each modality, reprojecting by QR. [Equations 15–35, pp. 5–7](https://openreview.net/pdf?id=CBPEC3Kbtv#page=5) orient signs for asymmetric ranges, spread energy locally by Hadamard transforms and optimize weight groups by pairwise proposals accepted on group quantization MSE. Folding the last permutation into the transform removes a separate reorder. The transform itself still costs time.

[Table 1, p. 8](https://openreview.net/pdf?id=CBPEC3Kbtv#page=8) reports a 122B five-task average of 84.63 with G128 against 86.33 BF16 and 80.02 DuQuant. The ungrouped COTQuant achieves 84.35. [Tables 2–3, p. 9](https://openreview.net/pdf?id=CBPEC3Kbtv#page=9) contain a more diagnostic comparison on 7B. Optimized grouping improves ordinary G128 by 0.47 points for the authors’ transform and 0.51 for DuQuant. Give both methods this optimization and the gap between them becomes 0.21. This makes a strong case for studying grouping separately.

## Which conclusions the discussion supports

- [ejWb](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=UB1taI9vZd) asked how task trade-offs enter retention and whether the headline scale has matched calibration and real speed evidence. [The authors](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=xwqLaXi9dR) divide means of raw benchmark scores. On 7B the ungrouped model loses to QuaRot by 0.60 on OCRBench and 0.54 on ScienceQA. [Their cost reply](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=Ljj7ThBuCT) gives about five hours of calibration versus one for DuQuant on 122B, with the same COCO samples, W4A4 and evaluation harness. [ejWb accepted fairness and maintained the score](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=ofFQWn8pba). [The later reply](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=nV6B7ZOcRI) correctly recomputes average per-task retention at 98.04% against 97.73% on 7B. It also discloses simulated INT4 on the P800. Its real 122B decode speedup of 1.17× is INT8, behind DuQuant at 1.33×. Both the average advantage and the original task losses survive.
- [gyxv](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=krx5dzfVNM) wanted newer rotations, non-Qwen evidence and alternatives to the specific permutation. [The comparison](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=EtKr8zuhqm) adds PeRQ on both smaller models, discusses ReSpinQuant without running it and adds InternVL2. Its ungrouped 78.38 versus 78.12 gives a 0.26-point lead, despite 0.20 in the [global response](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=8RzdVzzpDp). [Scheduling tests](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=SOassqm9b8) give 82.78 on 8B against random 81.93 and range-only 81.85. Those are useful controls for modality information broadly.
- [Z1GA](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=w7ahmWnIiB) distinguished this from the narrower test of overlap at fixed block size, rotation dimension and optimization budget. [The response](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=KlIviSLONo) reports 81.98 to 82.78, though two tasks decline and the table specifies W4A4 without establishing all three controls. It adds MQuant, explains how SplitQ assigns disjoint channels and reports MBQ at W4A8 following W4A4 failure. [Table 5, p. 16](https://openreview.net/pdf?id=CBPEC3Kbtv#page=16) times the 78.88 model. [The new G128 timing](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=S2GaB0Xo0h) attaches 79.44 to 7,700.8 prefill tokens/s and 7,576.7 MiB peak versus QuaRot at 10,030.4 and 7,123.9. The global response describes reviewer agreement and a correction, but no corresponding Z1GA follow-up appears in this archive.

After [inviting follow-up](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=UcqPlcP6Cd), the [chair](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=pbdr8HczPN) credited additional controls but judged novelty modest, with weaker prefill and unverified efficiency at the claimed scale. Preserve entire rows of evidence in the textbook. A 122B INT4 accuracy, 122B INT8 speed and 7B INT4 speed cannot be combined into one deployment result. For the mechanism, freeze the outlier union and rotation budget, shuffle which channels count as shared while preserving their number, and test whether gains track true overlap.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ejWb](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=UB1taI9vZd) | 70 | substantive | Returns to the headline scale after receiving the retention definition and smaller measurements. Separates the missing cost claim from the quality result. |
| [gyxv](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=krx5dzfVNM) | 60 | substantive | Asks for newer rotations and alternatives to the proposed permutation. No independent comparison reported. |
| [Z1GA](https://openreview.net/forum?id=CBPEC3Kbtv&noteId=w7ahmWnIiB) | 70 | substantive | Isolates overlap by fixing block size, rotation dimension and optimization budget. The requested comparison changes the interpretation of the gain. |

<!-- checked pages=1-16 reviews=all discussion=all -->
