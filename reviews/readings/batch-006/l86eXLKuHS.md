# Does Quantization Preserve How Language Models Answer? Causal-Equivariant Quantization for Symbol-Binding Circuits

Coverage | Paper: pp. 1–12, all extracted text including references. The extracted manuscript ends at the bibliography. Supplement details below come from archived notes | Reviews: 4/4 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · l86eXLKuHS](https://openreview.net/pdf?id=l86eXLKuHS) · [Reject](https://openreview.net/forum?id=l86eXLKuHS&noteId=uM7KTGguJk)

## Does the extra objective change the selected model?

Formatted multiple choice supplies a controlled way to change symbols while preserving an answer. [Eqs. 1–3, p. 3](https://openreview.net/pdf?id=l86eXLKuHS#page=3) separate format-equivariance error (FEE), a discrepancy between permuted-back output probabilities, from causal-effect distortion (CED), the RMS change in the effect of a component intervention on the answer margin. A model can agree on the winning label and differ in both. [Eqs. 4–7, pp. 4–5](https://openreview.net/pdf?id=l86eXLKuHS#page=4) rank heads using changes in raw and centered intervention signatures plus the full-precision effect magnitude. After protecting selected heads, the method chooses a **single global clipping factor out of nine** with five median-normalized losses. This last detail makes the additional objectives unusually easy to test.

[Table 2, p. 7](https://openreview.net/pdf?id=l86eXLKuHS#page=7) provides the right first comparison. At 2.72 effective matrix bits and three protected heads, worst-format accuracy averages 83.40 for CEQ, 83.88 for gradient selection and 82.68 for Fisher. Both alternatives have lower FEE. The 68.00 for uniform ternary RTN uses less precision. [Table 4, p. 8](https://openreview.net/pdf?id=l86eXLKuHS#page=8) shows +9.86 points on average over TaCQ on five pretrained tasks, with different quantization pipelines. Neither comparison isolates every causal claim.

## Why reviewers diverged

- [tyFD](https://openreview.net/forum?id=l86eXLKuHS&noteId=7wQRnc2Boc) liked the distinction between behavior and mechanism and the honest controlled tie. They asked about gradient approximations, fair calibration, offline cost, transfer and apparent table corruption. [The reply](https://openreview.net/forum?id=l86eXLKuHS&noteId=UQ02OOF8nV) defines the eight-entry controlled signature as four alphabet and four position means of ablation-induced margin changes. The archived tables agree with the authors on MMLU 63.40 standard and 55.26 worst, and the disputed leading digits and missing names are absent here. Supplement references remain hard to follow. Reported preparation for 2,560 heads on Qwen2.5-32B was 78.6 minutes and 74.6 GB on an A100. One clipping scalar can affect every quantized row.
- [ghU5](https://openreview.net/forum?id=l86eXLKuHS&noteId=B1d9iJKkJv) wanted a same-quantizer test, GQA details and evidence beyond ABCD-only probing and KL-only calibration. [The authors](https://openreview.net/forum?id=l86eXLKuHS&noteId=UFemx9sNBj) explain that protecting a query head also protects associated KV rows, charging shared elements once. Matrix bits exclude packing and scales. With matched row-wise 2/8-bit quantization, Qwen2.5-7B MMLU worst-format accuracy before and after identical calibration procedures was 48.60 → 52.40 for gradient, 49.00 → 52.70 for Fisher and 50.20 → 54.00 for CEQ. A modest allocation lead survives here. [The follow-up](https://openreview.net/forum?id=l86eXLKuHS&noteId=XcNjqDi0Jv) still required held-out intervention benefits and evidence that multiple discovery alphabets mattered.
- [2DHn](https://openreview.net/forum?id=l86eXLKuHS&noteId=Yo01cPJCCA) saw value in component tests but questioned practical reach and conceptual complexity. No dedicated author answer is archived. [The response to tyFD](https://openreview.net/forum?id=l86eXLKuHS&noteId=UQ02OOF8nV) concedes that equivalent answers in open-ended reasoning could test consistency only where a mapping is defensible. The proposed reference-continuation extension is untested.
- [qZDy](https://openreview.net/forum?id=l86eXLKuHS&noteId=8mNK5zHfYf) praised the controls and exhaustive small-model comparison, then asked about scale dependence and seed stability. [The paired results](https://openreview.net/forum?id=l86eXLKuHS&noteId=UliJm4fojc) explain nearly the entire calibration story. Four of five seeds pick exactly the same clip and model as KL alone. One switches from 0.80 to 0.65, improving intervention correlation by 0.057569 while losing 1.40 accuracy points. Accuracy and FEE used held-out examples. Intervention correlation and the supplementary CED used 60 calibration specifications. That CED normalizes a difference of mean signatures by the reference norm, unlike Eq. 3. It still responds to logit scale. Correlation adds complementary evidence on the same sample.

## A transferable stopping rule

[The chair](https://openreview.net/forum?id=l86eXLKuHS&noteId=cjRj1Ainrg) found component value and scope insufficient. Keep the claim to agreement on tested interventions. For any elaborate selection objective, report how often it selects a different artifact than its simplest competitor. On changed cases, test the claimed outcome on fresh examples under a second intervention and confidence-matched outputs. If almost every choice is identical, credit the shared clipping search for broad recovery and report incremental results seed by seed. A large jump from uncalibrated to calibrated in [§5.7, p. 9](https://openreview.net/pdf?id=l86eXLKuHS#page=9) cannot by itself justify the extra terms.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [tyFD](https://openreview.net/forum?id=l86eXLKuHS&noteId=7wQRnc2Boc) | 60 | substantive | Recognizes the controlled tie and queries approximation and calibration fairness. The cited appendices are missing. |
| [ghU5](https://openreview.net/forum?id=l86eXLKuHS&noteId=B1d9iJKkJv) | 70 | substantive | Requests the same quantizer and checks the meaning of head protection under grouped queries before revisiting component value. |
| [2DHn](https://openreview.net/forum?id=l86eXLKuHS&noteId=Yo01cPJCCA) | 50 | mixed | Raises practical reach and conceptual complexity without a dedicated archived reply to assess the exchange. |
| [qZDy](https://openreview.net/forum?id=l86eXLKuHS&noteId=8mNK5zHfYf) | 60 | substantive | Requests seed stability and scale dependence in the exhaustive comparison. The paired results come from the authors. |

<!-- checked pages=1-12 reviews=all discussion=all -->
