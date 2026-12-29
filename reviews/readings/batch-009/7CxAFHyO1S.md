# Beyond Exact Equivalence — Rethinking Quantization Preprocessing

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=7CxAFHyO1S#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=7CxAFHyO1S) · [Chair](https://openreview.net/forum?id=7CxAFHyO1S&noteId=jZMZzfRgpM) · [Reject](https://openreview.net/forum?id=7CxAFHyO1S&noteId=zChKuaRuHC)

## The constraint and the optimizer answer different questions

An exactly compensated change of coordinates leaves a model’s full-precision function unchanged. After rounding, some coordinates work much better than others. The authors ask whether this exactness requirement should persist during optimization. They fuse a randomized Hadamard initialization wherever the graph permits, then distill the teacher’s next-token distributions into the fake-quantized student by updating latent weights (pp. 6–7, Algorithm 1, p. 18). No extra rotations run online. This is a claim about the inference graph. Training still uses eight GPUs and a full teacher.

Proposition 1 (p. 5) follows from set inclusion. Proposition 2 has more teaching value. A scalar model maps a weight to its square. Either sign of the teacher weight 0.6 reproduces the same logit 0.36, but both weights round to values whose squares are one. Weight 0.4 changes the full-precision function yet rounds to zero, yielding lower forward KL. Crucially, the drift and rounding errors here point **the same way** (pp. 14–15). Improvement can occur without compensation.

## Test both the gain and the proposed reason

Table 1 (p. 8) compares 100 rotation updates on cross-entropy with 500 weight updates on distillation. Prefer Table 2 (p. 9). Both arms start identically and use the same 500 updates, forward KL, data, checkpoint-selection rule and W4A4 inference graph. Llama-3-8B perplexity falls from 15.9817 with Cayley rotations to 12.1814 with weight updates. Equal updates still leave different numbers of trainable parameters and possibly different training costs. Table 4 (p. 19) reports 13.7320 for a separate fixed-start adaptation comparison. Its contrast is before versus after training.

[AQHf](https://openreview.net/forum?id=7CxAFHyO1S&noteId=yQl5RswkLz) wants a clearer account of related work, when relaxation helps and direct evidence for cancellation. The [authors](https://openreview.net/forum?id=7CxAFHyO1S&noteId=LSQ9xIul34) distinguish prior fused-weight training and report a centered logit cross term of −0.3140 for relaxed Llama-3 versus −0.0007 for constrained training over 32 held-out sequences. This is useful descriptive evidence. The two errors share the same intermediate logits with opposite signs. Holding quantized outputs fixed while changing latent weights within rounding cells could change that diagnostic without changing performance. A stronger test would track the two squared terms alongside the interaction across a controlled drift sweep.

[3wdS](https://openreview.net/forum?id=7CxAFHyO1S&noteId=udl2pa0Usp) requests stronger PTQ, other distributions, deployable W3 and seed controls. The [reply](https://openreview.net/forum?id=7CxAFHyO1S&noteId=5eYklTOD1y) improves Llama-3 W3A4 perplexity from 22.66 to 16.17. Three training seeds favor relaxation on Llama-2 and TinyLlama with initializer seed fixed. [3wdS maintains rejection](https://openreview.net/forum?id=7CxAFHyO1S&noteId=uJOISPBEjt) over attribution, novelty and the unmatched GPTQ comparison. The [authors](https://openreview.net/forum?id=7CxAFHyO1S&noteId=HnlkMehvM4) defend restricting comparisons to graphs without online transforms. That leaves quantizer and reproduction differences (Table 7, p. 21).

## Widen the strongest competing explanation

[R5FH](https://openreview.net/forum?id=7CxAFHyO1S&noteId=6yn9XVYPWx) argues that existing QAT already releases equivalence and more degrees of freedom predict the result. The [authors](https://openreview.net/forum?id=7CxAFHyO1S&noteId=ylg9rEze6n) explain why external numbers lack matched conditions. [R5FH’s follow-up](https://openreview.net/forum?id=7CxAFHyO1S&noteId=VcoVTLYL9r) supplies a better design. Expand the exact family to valid affine transformations. Separately rerun an existing QAT recipe with and without this initialization. The first comparison tests the cost of exactness against the cost of restricting rotations. The second tests transfer of the initialization. The [final remarks](https://openreview.net/forum?id=7CxAFHyO1S&noteId=SDsO1iJCp3) emphasize the narrower controlled comparison. The [chair](https://openreview.net/forum?id=7CxAFHyO1S&noteId=jZMZzfRgpM) recognizes those gains and rejects for limited novelty and isolation.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [R5FH](https://openreview.net/forum?id=7CxAFHyO1S&noteId=6yn9XVYPWx) | 70 | substantive | Identifies existing unconstrained training as an alternative and returns to whether relaxation helps beyond the particular distillation recipe. |
| [AQHf](https://openreview.net/forum?id=7CxAFHyO1S&noteId=yQl5RswkLz) | 60 | substantive | Asks for direct cancellation evidence and a regime where relaxation should work. No independent measurement. |
| [3wdS](https://openreview.net/forum?id=7CxAFHyO1S&noteId=udl2pa0Usp) | 70 | substantive | Reassesses the improved three-bit result separately from whether the intervention beats ordinary distillation. |

<!-- checked pages=1-22 reviews=all discussion=all -->
