# STAD — Transferable Active Defense against Generative Image Steganography via Structural Feature Perturbations

Coverage | Paper: pp. 1–12, all extracted text including references. Referenced Appendices A and B are absent after the references. Separately, the chair mentions a rebuttal missing from the archive | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 3giqfYzxBf](https://openreview.net/pdf?id=3giqfYzxBf) · [Reject](https://openreview.net/forum?id=3giqfYzxBf&noteId=BthCybaEjf)

## The unit of success changes the conclusion

The authors ask whether a single image sanitizer transfers across five generative image methods while preserving visual quality. A frozen surrogate supplies a measure of spatial feature change. The system checks distortion after rounding and evaluates the saved file [§3.4](https://openreview.net/pdf?id=3giqfYzxBf#page=5). This is a valuable deployment check. The quantization is of image pixels. No weight compression is tested.

[Section 4.1 and Table 1](https://openreview.net/pdf?id=3giqfYzxBf#page=6) report two percentages. EA counts correctly recovered bits, while MA counts **consecutive eight-bit segments** with every bit correct. The target averages are 72.84% and 17.06%, respectively. [Table 2](https://openreview.net/pdf?id=3giqfYzxBf#page=7) gives mean PSNR of 30.35 dB, versus 25.34 for EBRA and 43.31 for Light. A table with different achieved distortion budgets shows distinct operating points. It cannot order methods for a user who fixes quality in advance.

## What the reviews add

[tycb](https://openreview.net/forum?id=3giqfYzxBf&noteId=qH1WqPvMcC) credits the frozen surrogate and asks about error correction, dependence on local structure, downstream false alarms, surrogate choice, component ablations and throughput. These are different assumptions. [Table 4](https://openreview.net/pdf?id=3giqfYzxBf#page=8) does test replacing the loss and dropping smoothing. It leaves edge weighting and intermediate activation changes entangled. A pass count in §3.4 gives no measured latency or memory. Error correction and flagging ordinary images matter for end use but neither is measured here.

[T9Jv](https://openreview.net/forum?id=3giqfYzxBf&noteId=cpnWWc7i4U) notices the distinction between never querying a target during inference and relying on it in development. [Page 5](https://openreview.net/pdf?id=3giqfYzxBf#page=5) names RDI-SWE as the source of development feedback. Report the selection data separately and assess a target held out from every setting choice. The reviewer also questions the theory of transfer and whether common postprocessing [Table 3](https://openreview.net/pdf?id=3giqfYzxBf#page=8) can stand in for restoration. The blanket dismissal of reconstruction in the [abstract](https://openreview.net/pdf?id=3giqfYzxBf#page=1) makes a reconstruction-only comparator central.

[tbC5](https://openreview.net/forum?id=3giqfYzxBf&noteId=v5sABP4N3H) credits the measured output, asks whether all components and the default iteration count earn their cost [Figure 4](https://openreview.net/pdf?id=3giqfYzxBf#page=9), and performs an unusually diagnostic arithmetic check. Count errors on the same complete segments. Each wrong segment costs at least one wrong bit, so in percentage points MA must be at least 100 − 8 × (100 − EA). No independence assumption is needed. The inequality survives averaging with common weights.

For Light on LDStega, EA of 97.26 gives a floor of 78.08, versus 50.06 reported. Even if EA includes a trailing fragment, an image with one or more complete segments has at most 15 counted bits per scored segment. The looser floor is still 58.90. This calculation assumes common image sets and consistent failure handling. Request per-image counts, missingness and denominators before interpreting the discrepancy. The reviewer specifically exempts STAD's own entries and leaves room to raise the score.

## The chair's evidence needs the same audit

A [discussion reminder](https://openreview.net/forum?id=3giqfYzxBf&noteId=mqgGlRubpR) mentions replies. Only the [chair report](https://openreview.net/forum?id=3giqfYzxBf&noteId=QmGti1n32J) supplies the new comparator numbers here. Reconstruction alone reportedly yields 63.9% EA and 4.2% MA. Absent quality measurements, this challenges a premise while leaving fair comparison open. The chair then interprets roughly 17% as the fraction of protected **images** yielding a complete message. Section 4.1 cannot support that inference without knowing how segments group into messages and images.

For PTQ, apply the same check to per-token error and exact sequence accuracy. Use the same examples and lengths, derive the feasible range, and investigate discrepancies in comparator rows as carefully as those in the proposed method.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer tycb](https://openreview.net/forum?id=3giqfYzxBf&noteId=qH1WqPvMcC) | 60 | mixed | Surfaces error correction and downstream false alarms. Broad ablation criticism overlooks the specific controls already present. |
| [Reviewer T9Jv](https://openreview.net/forum?id=3giqfYzxBf&noteId=cpnWWc7i4U) | 70 | substantive | Distinguishes development access from per-image access and challenges the reconstruction premise. Does not establish quality equivalence. |
| [Reviewer tbC5](https://openreview.net/forum?id=3giqfYzxBf&noteId=v5sABP4N3H) | 80 | substantive | Derives an independent counting inequality, locates affected comparator rows, and qualifies the inference for tails and failures. No raw per-image data to diagnose the cause. |

<!-- checked pages=1-12 reviews=all discussion=all -->
