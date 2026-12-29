# SGA-Sparse — Training Native SwiGLU Gates for Activation-Sparse and Low-Bit LLMs

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=9UjCKdjvkl#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=9UjCKdjvkl) · [Chair](https://openreview.net/forum?id=9UjCKdjvkl&noteId=nEAecGg60i) · [Accept](https://openreview.net/forum?id=9UjCKdjvkl&noteId=DZqa7oGIA8)

## Can the wrong router become the right one?

One could select FFN channels from the final product of the two SwiGLU branches. By then the model has already fetched both input projections. The authors instead use one dense branch to decide which rows of the other branch and columns of the output to fetch. They adapt the entire model, treating the hard selection mask as constant during backpropagation. Selected gates still receive a gradient through their contribution to the product (Eqs. 2–5, pp. 4–5 and Appendix B.1, p. 13).

On frozen Llama-3.2-3B at 85% channel sparsity, up-based selection wins 47.3 to 37.5 in eight-task mean accuracy (Table 9, p. 14). With matched training the gate overtakes it after roughly 2.5B tokens and eventually leads by 1.5 points. At 75% the four-seed ranges overlap (§4.3, p. 5). This interaction is stronger evidence than the large gap between 30B-token training and frozen competitors in Table 1. Table 2 (p. 7) also beats other trained sparse methods at 20B tokens. Tables 3–4 distinguish a short W4 recovery phase from the advantage of training with mixed W2/W4 throughout at the more aggressive target.

## Three ways to interrogate the system claim

- [sSpP](https://openreview.net/forum?id=9UjCKdjvkl&noteId=Dx3ddvIiEl) traced the new dependency between gate computation, selection and sparse weight access. Figure 3b (p. 8) times isolated projections. The [complete A100 implementation](https://openreview.net/forum?id=9UjCKdjvkl&noteId=RBRflo9FuU) gives 1.42× at FFN level and 1.25× in whole-model decoding over dense W4 on 8B. [Threshold-based CATS, RECAP and generation tests](https://openreview.net/forum?id=9UjCKdjvkl&noteId=GFbD10kSHE) broaden coverage. RECAP closes some of the frozen gap. The stronger baseline still lacks the training budget and long-context evaluation remains open.
- [NRUr](https://openreview.net/forum?id=9UjCKdjvkl&noteId=dP4oQPnWvL) requested the costs omitted from Eq. 7 (p. 6), a memory-bound test and agentic tasks. [Counting scales](https://openreview.net/forum?id=9UjCKdjvkl&noteId=oPVD4tGByj) raises the 3B traffic estimates to 2.58 and 1.58 bits per quantized parameter. Top-k takes a reported 5–7% of a decode step. At batch one, 128 prompt tokens and 256 generated tokens, the exact selector yields 1.06–1.25× over dense W4 depending on size. [Coding and instruction tasks](https://openreview.net/forum?id=9UjCKdjvkl&noteId=w9r54TuqI7) extend base-model coverage without testing tool use.
- [HeBK](https://openreview.net/forum?id=9UjCKdjvkl&noteId=ZgGrpADdGX) questioned architecture dependence, memory, speed, seeds, knowledge retention and unequal training. [Additional models](https://openreview.net/forum?id=9UjCKdjvkl&noteId=ogQaB36zGX) favor the trained gate at 85% even on a looped transformer, while its 75% accuracy trails up by 0.1 point there. The 8B W4 model still stores about 4.9 GB despite an estimated 2.4 GB of weight reads per token. [AWQ, repeated runs and harder tasks](https://openreview.net/forum?id=9UjCKdjvkl&noteId=pB66ssU5u8) strengthen the evidence. Extending one dense 1B W2 run by 10B tokens barely changed it, leaving most of the unequal budgets in Tables 7–8 untested. [HeBK supported acceptance while retaining the score](https://openreview.net/forum?id=9UjCKdjvkl&noteId=d44e2Lk74l).

## What earned the acceptance

The [chair](https://openreview.net/forum?id=9UjCKdjvkl&noteId=nEAecGg60i) called the case borderline and credited the matched comparisons. Detailed on-device results and end-to-end comparisons with dense W3/W2 remained missing. The exact selector and a faster threshold variant also offer different sparsity guarantees. Keep the training-induced ranking reversal as the discovery. If making a deployment recommendation, separately report resident bytes, bytes read per token, and realized throughput against the alternative a user would actually run.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [sSpP](https://openreview.net/forum?id=9UjCKdjvkl&noteId=Dx3ddvIiEl) | 70 | substantive | Follows the dependency from gate to sparse access and questions what isolated projection timing can establish. |
| [HeBK](https://openreview.net/forum?id=9UjCKdjvkl&noteId=ZgGrpADdGX) | 60 | substantive | Weighs breadth and unequal training alongside retention. A follow-up distinguishes unresolved issues from the decision. |
| [NRUr](https://openreview.net/forum?id=9UjCKdjvkl&noteId=dP4oQPnWvL) | 70 | substantive | Challenges the costs excluded from the traffic equation and the workload needed for that model to matter. |

<!-- checked pages=1-16 reviews=all discussion=all -->
