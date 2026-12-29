# Activation Function Informed Quantization

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 1 author reply and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=zxAPHZNFt8#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=zxAPHZNFt8) · [Chair](https://openreview.net/forum?id=zxAPHZNFt8&noteId=dFp2Mf8h4j) · [Reject](https://openreview.net/forum?id=zxAPHZNFt8&noteId=ptBT7tps2J)

## An oracle that fails with the correct sign

AFIQ proposes choosing low-precision computation based on the activation that follows it. An error in an input deep in the negative region of GELU may scarcely change its output. In Table 1 on DeiT-Tiny, when only negative preactivations come from quantized computation, accuracy falls from 72.1 to 70.7. Quantizing just the far smaller positive subset costs 4.1 points. It is an informative asymmetry even though the experiment does not equalize the number of affected entries.

Sections 4.4–5 replace that elementwise oracle with a cached choice of entire output channels. The first 20% of dot-product terms predict signs in a calibration batch, after which a permutation separates channels into two contiguous groups. Vision uses mixed W4A4 and FP16. Language models start from AWQ weights and use W8A8 computation for selected channels after W4A4 gave exploding perplexity. Section 4.4.2 says the negative fraction must exceed a threshold, yet the quantized share **increases** with the threshold in Tables 3–5. An upper bound on the positive fraction would fit that direction. Verify the implemented rule.

## Separate three failure modes before refining the predictor

[5f2w](https://openreview.net/forum?id=zxAPHZNFt8&noteId=v2KtxJSnZ7) worries about sign prediction across activations and calibration across domains. Appendix F gives within-stream stability at just one threshold. Llama-2-7B scores 99.9% on that measure when only 0.2% of channels are selected (Table 5). Report overlap for selected channels and accuracy under transfer at the intended speed setting.

[Zk6z](https://openreview.net/forum?id=zxAPHZNFt8&noteId=qGSq7h6uFT) asks whether local derivatives predict downstream loss and calls for stronger baselines. Table 11 already gives a striking reason to investigate. **Even selecting by the true sign**, OPT-6.7B goes from 11.0 to 8,718.7 perplexity while Llama-2-7B stays at 5.6. The selected shares differ (96.6% versus 70.2%) and the appendix does not isolate the cause. A negative ReLU input has zero local derivative but a finite perturbation can cross zero. Measure sign crossings and postactivation error by distance to zero at matched fractions before blaming prediction. For gated units also measure amplification by the other branch.

[JZc6](https://openreview.net/forum?id=zxAPHZNFt8&noteId=1xXMUQWEab) catches the AWQ comparison, missing competitive W8A8 controls, lack of successful LLM W4A4 evidence and dangling section reference. Crucially, Section 5.2’s average 17% speedup comes from mixed INT4/FP16 **vision-shaped linear kernels**. Some shapes slow down. Neither language-model inference nor a full vision pipeline has that measured gain. [BA3p](https://openreview.net/forum?id=zxAPHZNFt8&noteId=vhensFli7T) proposes FP8 versus mixed FP4/FP8 with two-level scaling. The claimed difference between vision and language speedups remains a hypothesis.

The [authors](https://openreview.net/forum?id=zxAPHZNFt8&noteId=ChD6p0ZXRs) reserve calibration transfer, more tasks, sensitivity studies and new formats for resubmission. The [chair](https://openreview.net/forum?id=zxAPHZNFt8&noteId=dFp2Mf8h4j) cites limited novelty, comparisons and LLM evidence, although the reviews by JZc6 and Zk6z more directly question what was compared and explained.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [5f2w](https://openreview.net/forum?id=zxAPHZNFt8&noteId=v2KtxJSnZ7) | 60 | mixed | Distinguishes predictor transfer from calibration-set transfer. The claimed need for complex runtime caching overlooks offline permutation. |
| [Zk6z](https://openreview.net/forum?id=zxAPHZNFt8&noteId=qGSq7h6uFT) | 60 | mixed | Requests a link between local gradients and downstream impact. Extends the measured speed trend beyond the tested shapes. |
| [JZc6](https://openreview.net/forum?id=zxAPHZNFt8&noteId=1xXMUQWEab) | 70 | substantive | Matches comparison precision to Table 5 and checks the scope of Figure 3. Acknowledging the reported failed four-bit attempt would sharpen the critique. |
| [BA3p](https://openreview.net/forum?id=zxAPHZNFt8&noteId=vhensFli7T) | 60 | mixed | Proposes a hardware-relevant baseline and alternative scaling format. Assumes a measured cross-modality speed difference where language timings are absent. |

<!-- checked pages=1-16 reviews=all discussion=all -->
