# CMPS — Constrained Mixed Precision Search

Coverage | Paper: pp. 1–22, all extracted text including references, including the revision appendices C and D | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · JWjz9JVSXw](https://openreview.net/pdf?id=JWjz9JVSXw) · [Reject](https://openreview.net/forum?id=JWjz9JVSXw&noteId=uPkri0EObg)

## Can a continuous budget guarantee a discrete artifact?

CMPS freezes weights and learns softmax mixtures of two emulated MX formats per layer. [Equations 5–6](https://openreview.net/pdf?id=JWjz9JVSXw#page=4) bound the parameter-weighted average cost. [Algorithm 1](https://openreview.net/pdf?id=JWjz9JVSXw#page=6) anneals a penalty and rounds. The appeal is direct control over a resource chosen by the user. Three promises deserve separate tests. Does the continuous optimizer stay feasible, does the exported allocation fit, and does it spend the available bits more effectively than another allocator?

[Equations 7–10](https://openreview.net/pdf?id=JWjz9JVSXw#page=5) contain a sign conflict. If slack and multiplier are both nonnegative, their product cannot equal negative μ for positive μ. A consistent minimization uses loss minus multiplier times slack and a positive perturbed product. The resulting log barrier in Equation 12 is sensible on positive slack. The [actual softplus surrogate](https://openreview.net/pdf?id=JWjz9JVSXw#page=15) stays finite at the boundary and extends into violation. Merely optimizing it provides no strict feasibility certificate.

## Three requests and the revised evidence

- [aocK](https://openreview.net/forum?id=JWjz9JVSXw&noteId=zOiYgAhNN6) makes two explicit conditions for possible reconsideration, another search setting and a numerical comparison to other allocation methods. [The response](https://openreview.net/forum?id=JWjz9JVSXw&noteId=dLrKZ4ZFNs) provides [budget sweeps, pp. 21–22](https://openreview.net/pdf?id=JWjz9JVSXw#page=21) while defending uniform MX controls to isolate format. Keeping formats fixed is appropriate. It still permits a greedy or sensitivity-based search over the very same choices. Uniform controls test mixing as a whole. Neither a second allocator nor integer mixtures appear in the revision.
- [oKC4](https://openreview.net/forum?id=JWjz9JVSXw&noteId=MnytU0GO6J) asks for quantization details, a real accounting of search gradients, task breadth, model scale and a narrower hardware claim. [The answer](https://openreview.net/forum?id=JWjz9JVSXw&noteId=PQdggfdixZ) clarifies that weights alone vary in the main results, estimates roughly twice the original memory during search and adds 4B, activation and ARC tests. [Table 1](https://openreview.net/pdf?id=JWjz9JVSXw#page=16) reports runs up to 52.8 minutes, beyond the 32-minute range on p. 8. Appendix C is explicitly headed [MXFP4 activations](https://openreview.net/pdf?id=JWjz9JVSXw#page=18) despite [the global response](https://openreview.net/forum?id=JWjz9JVSXw&noteId=Y1MD91lMPk) mentioning both MXFP4 and MXFP8 activations. Measured peak memory broken out by tensor type would address the harder question.
- [cXc3](https://openreview.net/forum?id=JWjz9JVSXw&noteId=kM2BVpcBK5) puts the algorithm's feasibility postcondition against the actual overages. [The reply](https://openreview.net/forum?id=JWjz9JVSXw&noteId=zaK1AwnYhj) concedes the missing guarantee and clarifies random C4 sampling. [Figure 3](https://openreview.net/pdf?id=JWjz9JVSXw#page=7) identifies OPT-125M and Qwen2.5-0.5B as overruns. Small violations still matter for fixed capacity. A discussion of bandwidth gives no measured latency. No promised integer result is archived.

The [chair](https://openreview.net/forum?id=JWjz9JVSXw&noteId=OerocdaHu5) credits revision and remains unconvinced by the refusal of competing methods. Reconcile the paper's own comparisons too. [Page 2](https://openreview.net/pdf?id=JWjz9JVSXw#page=2) claims a 9.06 C4 perplexity improvement on Qwen2.5-1.5B. [Table 2](https://openreview.net/pdf?id=JWjz9JVSXw#page=17) shows 15.58 uniform MXFP4 and 15.95 mixed, a regression. Gemma-3-4B-it does improve from 25.86 to 18.59. Retain that local result.

## A ten-line test before scaling

Give a layer holding 10% of the parameters probability 0.60 of MXFP8 and all others 0.001. With costs 4.25 and 8.25 the relaxed average is 4.4936. Independent argmax rounding yields 4.65. One such case disproves a universal claim. Include a deterministic repair, count excess bytes before repair and publish quality after it. Compare to a greedy upgrade using the same byte ceiling and calibration set. If both win equally over uniform quantization, the case for selective precision survives while the specific optimizer still needs evidence.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer aocK](https://openreview.net/forum?id=JWjz9JVSXw&noteId=zOiYgAhNN6) | 60 | substantive | Names two distinct reconsideration conditions and distinguishes varying formats from varying budget. Does not work through a matched-format competing search. |
| [Reviewer oKC4](https://openreview.net/forum?id=JWjz9JVSXw&noteId=MnytU0GO6J) | 70 | substantive | Challenges the saved-activation assumption by tracing the gradient path and distinguishes model size from device performance. No measured memory breakdown. |
| [Reviewer cXc3](https://openreview.net/forum?id=JWjz9JVSXw&noteId=kM2BVpcBK5) | 60 | substantive | Cross-checks feasibility language against over-budget results. The claim of a single dataset overlooks the separate evaluation corpora. |

<!-- checked pages=1-22 reviews=all discussion=all -->
