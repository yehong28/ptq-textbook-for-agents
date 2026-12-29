# Modality-Aware Quantization: Balancing Visual and Textual Fidelity in Multimodal Compression
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 9 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=n0pSH3hOJA) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=n0pSH3hOJA&noteId=fDZ8Etqk1b)

## The baseline that recovered 51 points

The intended correction is to the *calibration objective* for a shared decoder. If hundreds of high-amplitude image patches and a few text tokens compete for the same reconstruction parameters, aggregate MSE can allocate most capacity to visual tokens. [Figure 1](https://openreview.net/pdf?id=n0pSH3hOJA#page=5) shows a Qwen-VL example near ±40 versus roughly ±0.25. An extreme-value gap does not by itself establish either total error or semantic importance.

[Sections 3.2–3.3](https://openreview.net/pdf?id=n0pSH3hOJA#page=6) change three things. The vision stack replaces LayerNorm with RMSNorm. FlatQuant learns transforms throughout the encoder, projector and decoder. [Eq. 14](https://openreview.net/pdf?id=n0pSH3hOJA#page=7) then separately averages decoder reconstruction error over each modality, weights text by one and vision by the ratio of mean text to vision magnitudes times β = 0.1. Separate averaging already addresses token counts. The coefficient addresses scale and a hypothesized sensitivity gap. Neither orthogonal invariance nor folding rotations generally makes RMSNorm equal to LayerNorm. A nonzero constant vector gives different normalized outputs without centering. A floating-point equivalence check is needed.

[Table 1](https://openreview.net/pdf?id=n0pSH3hOJA#page=8) uses 128 COCO images, up to 256 visual tokens, per-channel weights and per-token activations. On full W4A8 Qwen-VL-Chat, TextVQA improves from MQuant's 56.57 to 59.27. The headline W4A4 contrast is 0 versus 55.72. [Table 2](https://openreview.net/pdf?id=n0pSH3hOJA#page=9) isolates the weighting on a different, milder W8A8 vision and W4A8 language setup. Its gains over unweighted COCO are 0.61 points on Qwen-VL and 0.47 on InternVL2. [Appendix A.1](https://openreview.net/pdf?id=n0pSH3hOJA#page=12) discloses author LLM assistance with writing.

## Three reviewers, three tests

[By4A](https://openreview.net/forum?id=n0pSH3hOJA&noteId=igp4ewlJMS) reports having reproduced usable MQuant with W4A4 language, questions whether the methods share activation scaling, and suspects that FlatQuant supplies the gain. This is the highest-value intervention.

- The [final reply](https://openreview.net/forum?id=n0pSH3hOJA&noteId=5hlK8BVNxi) specifies static weight RTN and dynamic activation RTN. With dynamic activations MQuant scores **51.08** at W4A4 against 55.72, leaving a 4.64-point method gap. Its MME even exceeds MAQ, 1360 to 1322. GPTQ is optional. The reply labels two different pairs of results full W4A4, so identify runs by both vision and language precision before reusing the table.
- [The reproduction reply](https://openreview.net/forum?id=n0pSH3hOJA&noteId=m40tQVCi3P) says the authors still see near-zero with the official static setup on Qwen-VL-Chat. The disagreement over that exact run remains. On Qwen2-VL-7B, MQuant actually leads full W4A4 TextVQA 81.39 to 80.43 while MAQ leads the average. They also add LLaVA-1.5-13B and language-only MBQ and VLMQ comparisons with different bit budgets.
- [Visual-tail diagnostics](https://openreview.net/forum?id=n0pSH3hOJA&noteId=aGMOtrjKvQ) show excess kurtosis dropping from 70.49 to 4.14 at attention input but only 112.81 to 108.40 at output. The estimated 1.3× calibration time versus MBQ conflicts with the later little over two hours versus about one hour. No matched latency table resolves the inference claim or the tension with §6.
- The [figure and component response](https://openreview.net/forum?id=n0pSH3hOJA&noteId=HrrhDqjgUh) shows weighting added to single-pass MQuant at W4A8 **reduces** the average from 51.66 to 51.46. Its iterative comparison gains 54.17 to 54.78. The latter weighted row matches the optional GPTQ run in the final reply, not the main RTN run. Different optimization engines and settings leave the necessity of iteration open.

[aBUB](https://openreview.net/forum?id=n0pSH3hOJA&noteId=NKhSi4i4u4) asks for the two factors separately and a β sweep. The [ablation](https://openreview.net/forum?id=n0pSH3hOJA&noteId=4f6gakqqTZ) gives means of 53.95 unweighted, 53.96 β only, 54.17 α only and 54.24 together. The three nearby β values give 53.67, 54.24 and 54.17. The [authors infer robustness](https://openreview.net/forum?id=n0pSH3hOJA&noteId=YR2avOBVH9), but α supplies most of this gain and the unweighted row leads OCRBench, ScienceQA and MMMU. The unweighted TextVQA number 59.65 matches Table 2's C4 row, while COCO there is 59.57. Exact calibration data and averaging need reconciliation.

[hjdw](https://openreview.net/forum?id=n0pSH3hOJA&noteId=SHrJ3Lw9lP) asks when the inequalities bind, whether actual optima display the trade-off and whether interactions or rotation break the argument. [Appendix A.2](https://openreview.net/pdf?id=n0pSH3hOJA#page=13) proves weak monotonicity for global minimizers by adding the two optimality inequalities. Shared minimizers allow equality even at different weights. The strict claim on p. 6 and a rule for selecting α do not follow. The [reply](https://openreview.net/forum?id=n0pSH3hOJA&noteId=Wl13X7b6xQ) correctly separates nonconvexity from global optimality, but specifies maximum activations instead of Eq. 10's means. It reports task averages 51.43 to 51.79 and links logs, omitting the requested four loss values from the note. The [implementation clarification](https://openreview.net/forum?id=n0pSH3hOJA&noteId=dW2y09q1H6) fixes α once and jointly learns rotations and quantizer parameters. Reweighting gradients is compatible with a function-preserving transform.

The [cross-modal experiment](https://openreview.net/forum?id=n0pSH3hOJA&noteId=kIihdH7wMp) on 32 COCO examples finds mean RTN spillover ratios of 0.0058 vision to text and 0.0004 in reverse. The [chair](https://openreview.net/forum?id=n0pSH3hOJA&noteId=AJGFGOX7h1) counts independence as addressed and retains attribution and cost concerns. There is a further distinction. Squared error on disjoint output rows adds exactly. Perturbing both inputs at once can still create nonlinear interactions in each row. Separate perturbations cannot bound this joint effect.

## Textbook correction

Cross static versus dynamic activations with identical normalization, rotations, final rounding and calibration samples. Inside each cell compare pooled MSE, equal modality means, scale-only weighting and the full rule. For cross-modal coupling save outputs for neither, each and both input perturbations, then compute the joint output minus both single outputs plus the original. This tests the actual interaction while keeping the decoder context intact.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [By4A](https://openreview.net/forum?id=n0pSH3hOJA&noteId=igp4ewlJMS) | 80 | substantive | Reports a personal reproduction discrepancy and identifies exactly the activation-policy mismatch that restores the comparator. The reviewer’s own run settings are incomplete. |
| [aBUB](https://openreview.net/forum?id=n0pSH3hOJA&noteId=NKhSi4i4u4) | 60 | substantive | Requests separate scale-only and prior-only controls and a sensitivity sweep. Credits the extreme compression result without testing the baseline configuration. |
| [hjdw](https://openreview.net/forum?id=n0pSH3hOJA&noteId=SHrJ3Lw9lP) | 70 | substantive | Distinguishes global from achieved minima and asks for both measured losses. The independence question combines output partitioning and input coupling, which need separate tests. |

<!-- checked pages=1-14 reviews=all discussion=all -->
