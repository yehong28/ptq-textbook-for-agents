# HyperHadamard — Layout-Aware Hadamard Transforms on Tensor Cores

Coverage | Paper: pp. 1–15, all extracted text including references | Reviews: 3/3 | Discussion: 16/16 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · W9gciOf15Z](https://openreview.net/pdf?id=W9gciOf15Z) · [Accept](https://openreview.net/forum?id=W9gciOf15Z&noteId=W42tTCP0wq)

## Why the size of the call changes the evidence

A rotation embedded in a checkpoint fixes the matrix. Padding to a convenient Hadamard length changes that matrix. HyperHadamard exploits a different freedom. Butterfly stages commute in exact arithmetic, so track which axes have already run and choose pending axes already in tensor-core operand slots [Lemma 1, p. 4](https://openreview.net/pdf?id=W9gciOf15Z#page=4), [typed fragment, pp. 5–6](https://openreview.net/pdf?id=W9gciOf15Z#page=5). For H256 the authors exhibit four matrix instructions with local reindexing. At larger lengths they retain a shared-memory boundary [Appendix A, pp. 12–13](https://openreview.net/pdf?id=W9gciOf15Z#page=12). The separate FP32 projection path preserves the arithmetic tree. Authors disclose LLM help with writing and cluster jobs on p. 12.

The H100 sweep approaches bandwidth saturation at small lengths and beats HadaCore by 52–59% at length 32768 [operator experiments, pp. 7–8](https://openreview.net/pdf?id=W9gciOf15Z#page=7). For an irregular Llama-3.1-8B checkpoint, moving off stock dense FP64 gives 14.70× in vLLM. Matching the factorization with Dao plus cuBLAS leaves 1.915×. On the power-of-two 1B model, prefill improves just 1.022–1.052× [§4.2, p. 8](https://openreview.net/pdf?id=W9gciOf15Z#page=8). Likewise the full 1.747× projector result includes gather and sign optimizations, and its pipeline improves 1.015× [Table 1, p. 9](https://openreview.net/pdf?id=W9gciOf15Z#page=9).

## Which objections changed the experiment

* [oTr2](https://openreview.net/forum?id=W9gciOf15Z&noteId=ha3qPZRBp4) reconstructed an apparent impossibility. Transform time falls from 126.2 to 85.6 ms. How could the dominant savings come from H8192 when its speedup in the sweep barely reaches 1.05×? The reviewer proposed matching both the embedded baseline and row count. [B200 sweep](https://openreview.net/forum?id=W9gciOf15Z&noteId=TH9Q78FvBU) and [Table R3.2](https://openreview.net/forum?id=W9gciOf15Z&noteId=D8qdX4lrGI) distinguish hardware and workload. At 2048 × 8192 on H100 the gain is 1.57× over embedded and 1.55× over standalone HadaCore. The original sweep held total elements at 2³⁰, far past peak relative advantage. Subtracting 40.6 ms from 819.3 predicts 1.052×. The arithmetic closes.
* The same review requested small batches, microscaling, adaptive baselines, rotation interactions, rounding and prior scheduling work. [Table R3.6](https://openreview.net/forum?id=W9gciOf15Z&noteId=90vMTgabAO) fixes decode via partial blocks and four warps per row. Full rotations beat H128 for MXFP4 but lose for NVFP4. Across five more draws H14336 alone hurts relative to H1024, and combining both full rotations can change sign [compare Appendix H](https://openreview.net/pdf?id=W9gciOf15Z#page=15). [Adversarial FP32 checks](https://openreview.net/forum?id=W9gciOf15Z&noteId=Ckvl4wgV5g) identify a subnormal flush caveat. [Prior layouts](https://openreview.net/forum?id=W9gciOf15Z&noteId=Mscnwwjxab) clarify novelty. Learned alternatives remain unmeasured at matched cost.
* [vdsM](https://openreview.net/forum?id=W9gciOf15Z&noteId=sYgZiKo4uK) asks whether forcing one materialization at a cost of only a few percent really explains the entire speedup. [Profiling reply](https://openreview.net/forum?id=W9gciOf15Z&noteId=WKLncagyJB) varies occupancy and pipelining, with hardware-dependent effects. The decisive fixed-kernel stage-order swap is still absent. [Artifact inventory](https://openreview.net/forum?id=W9gciOf15Z&noteId=xbh68TalMt) distinguishes original and added scripts, which I did not run.
* [HykP](https://openreview.net/forum?id=W9gciOf15Z&noteId=kELtKfaWjg) challenges systems scope, the dense comparator and practical coverage. [Authors](https://openreview.net/forum?id=W9gciOf15Z&noteId=KRgDWKwyNE) correctly identify 1.915× as end to end. The requested [HadaCore plus cuBLAS](https://openreview.net/forum?id=W9gciOf15Z&noteId=XfUSTQiHiv) reduces this to 1.123×. Real BF16 rotation kernels retain the W3A4 quality benefit, yet the matching GEMM is unavailable for whole-model timing. [Continuous batching](https://openreview.net/forum?id=W9gciOf15Z&noteId=Vd0Y9aqsq8) gives 13.1× over stock only. [Summary of limitations](https://openreview.net/forum?id=W9gciOf15Z&noteId=YBaMo6v1H0) leaves deployment prevalence open.

The [authors’ closing note](https://openreview.net/forum?id=W9gciOf15Z&noteId=QtxXxxDDxv) mentions an earlier 2. The [chair](https://openreview.net/forum?id=W9gciOf15Z&noteId=5nc4kcdutF) records 3/4/3 and no discussion from reviewers. Acceptance rewards a bounded systems contribution. Never infer a particular voter's reason from this sequence.

## Reusable test

Replay the exact shape histogram against the embedded operator. Multiply each frequency by time saved, sum and compare with whole-job savings. A mismatch can reveal a hidden size regime. Keep the quality experiment, checkpoint compatibility and speed advantage over the best available substitute as three separate claims.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer oTr2](https://openreview.net/forum?id=W9gciOf15Z&noteId=ha3qPZRBp4) | 80 | substantive | Reconstructs the savings by transform and proposes two competing explanations the authors can actually separate. No follow-up confirms which evidence changed the rating. |
| [Reviewer vdsM](https://openreview.net/forum?id=W9gciOf15Z&noteId=sYgZiKo4uK) | 70 | substantive | Compares the magnitude of the ablation with the aggregate speedup and isolates confounded scheduling choices. Explicitly leaves the archive unchecked. |
| [Reviewer HykP](https://openreview.net/forum?id=W9gciOf15Z&noteId=kELtKfaWjg) | 60 | mixed | Identifies the strongest compositional fallback and an important precision mismatch. Misclassifies the original structured end-to-end measurement. |

Additional thread records · [Authors 15](https://openreview.net/forum?id=W9gciOf15Z&noteId=ANGQKlySYL) · [Authors 16](https://openreview.net/forum?id=W9gciOf15Z&noteId=ZLBIEHqCwF) · [Authors 17](https://openreview.net/forum?id=W9gciOf15Z&noteId=IUYEaolfMk) · [Area Chair DQCr 18](https://openreview.net/forum?id=W9gciOf15Z&noteId=j2cAafH7vH)

<!-- checked pages=1-15 reviews=all discussion=all -->
