# Towards Efficient Post-Training Quantization For Large Vision-Language Models Via Token-Wise Redundancy Elimination

Coverage | Paper: pp. 1–21, all extracted text including references, including revised Appendices A–F. Supplementary code mentioned in the abstract was not inspected | Reviews: 3/3 | Discussion: 14/14 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · CXVf8Vx2E2](https://openreview.net/pdf?id=CXVf8Vx2E2) · [Reject](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=SfUUqbQYHQ)

## What a gradient actually buys

VLMQ asks whether reconstruction treats redundant image tokens as too many equally valuable observations. [Table 1](https://openreview.net/pdf?id=CXVf8Vx2E2#page=4) offers an informative pilot. Weighting half the visual tokens randomly by 0.01 raises INT3 DocVQA from 88.09 to 88.48, while weighting three quarters drops it to 87.87. A single [local backward pass](https://openreview.net/pdf?id=CXVf8Vx2E2#page=6) compares attention outputs under original and upstream-quantized inputs. Mean absolute gradients of Q/K/V/O projection outputs give diagonal token factors G. [Equation 19 and Algorithm 1](https://openreview.net/pdf?id=CXVf8Vx2E2#page=17) use XG²Xᵀ in the weighted regression and leave MLP projections on the base solver. No token pruning during inference follows from this.

The first-order identity in [Theorem 4.1](https://openreview.net/pdf?id=CXVf8Vx2E2#page=5) and [Appendix D](https://openreview.net/pdf?id=CXVf8Vx2E2#page=18) motivates considering gradients. A signed dot product does not uniquely imply squaring a mean absolute score and discarding direction. The approximation remainder also needs the perturbation magnitude. If upstream quantization has yet to begin, identical inputs make the displayed block MSE gradient zero. Specify the initial-block fallback and how near-zero Hessians are damped before reproducing the update.

## The reviewers elicit different controls

- [RFpm](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=2JSLxR5l5x) asks for identical code with equal weights, checks collapsed AWQ/MBQ runs, spots weaker cells and requests crossing both base solvers with weighting. [The reply](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=VcZn1bXlNn) describes official implementations but neither cited method supplies a validated two-bit recipe for this case. Its random-subset grid still weights tokens unequally. [Table 4](https://openreview.net/pdf?id=CXVf8Vx2E2#page=9) has **zero of nine** random settings beating GPTQ on DocVQA and two on TextVQA, contrary to the claimed frequent win. Table 5 actually supplies the identity control at INT3, 69.03 versus 69.70. The [crossed comparison](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=0SJadf0fMg) now in [Table 15](https://openreview.net/pdf?id=CXVf8Vx2E2#page=21) is persuasive. At INT2g128 on Qwen2.5-VL-7B, weighting improves GPTAQ by 10.41 points yet ends at 52.10, below unmodified GPTQ's 55.58. Weighted GPTQ reaches 57.46. The [answer on unusually strong competitors](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=OGvpaQcXva) gives no reason to discard them.
- [ZiWz](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=H47p9zAEZ6) asks whether benefits survive captioning, other solvers, online inputs and full-scale deployment. The authors distinguish [token weighting from weight precision allocation](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=rYakLrRIzq) and [gradient extraction from block retraining](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=Yz8LjYxF2u). Their [timing](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=ELlsmMfzcD) shows individual W3 linear kernels versus FP16. It does not measure whole-model latency or an incremental VLMQ gain over GPTQ. [Integration evidence](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=ThyxP0o5Ny) remains within two related weight-only solvers. [Streaming](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=aew5rZXXUG), [QAT and cross-modal alignment](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=VGtdlUBxAa) remain proposals or indirect inferences from task scores.
- [x6UG](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=Us7w4HLRox) notes narrow higher-bit gains and asks about language, memory and scale. [The near-ceiling argument](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=2R9GItCUp5) only goes so far. [Added results](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=Rs8TcZ87Zd) show 74.31 versus GPTQ 74.20 at 32B INT3, and HellaSwag 53.19 versus 51.29 at 7B INT2, still far from 77.63 full precision. The 32B H100 calibration takes 0.94 hours in the reply versus 1.21 in [Table 9](https://openreview.net/pdf?id=CXVf8Vx2E2#page=10). That table gives GPTQ 0.86 hours and GPTAQ 1.08, making the extra cost comparator-dependent.

The [chair](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=LxtUbVD2xm) still questions baseline tuning, generalization and expense after [revision](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=CGtadwmPSh) and [rejects](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=SfUUqbQYHQ). Poor tuning remains a concern, without independent proof of an implementation error.

## The next inexpensive test

Shuffle G **within each modality** while preserving its histogram, keep the solver, calibration examples and damping fixed and compare to true G and the identity. This isolates token ranking from changing total visual weight. Report per-task deltas, including the [16.45-point Chinese MME gain](https://openreview.net/pdf?id=CXVf8Vx2E2#page=8) alongside the much smaller average. Fix the ScienceQA parser across all systems. [Appendix F](https://openreview.net/pdf?id=CXVf8Vx2E2#page=20) reports author LLM language polishing only.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer x6UG](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=Us7w4HLRox) | 50 | substantive | Retains review-form instructions, which alone reveal little about authorship. Identifies the small-model reversal and asks for a language-only check. |
| [Reviewer ZiWz](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=H47p9zAEZ6) | 60 | mixed | Raises specific distinctions between calibration and deployment costs. Proposed comparators also change the precision or training regime. |
| [Reviewer RFpm](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=2JSLxR5l5x) | 70 | substantive | Requests the crossed solver experiment and checks both model and benchmark reversals. The assumption that GPTAQ is the stronger base at two bits fails here. |

Additional thread records · [Authors 13](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=TuvOllZxd2) · [Authors 16](https://openreview.net/forum?id=CXVf8Vx2E2&noteId=IWEZFTxibc)

<!-- checked pages=1-21 reviews=all discussion=all -->
