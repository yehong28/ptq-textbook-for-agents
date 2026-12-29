# Hardware-Native Joint Sparse-Quantization for Trillion-Scale Mixture-of-Experts

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=6PlfDcC0PM#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=6PlfDcC0PM) · [Chair](https://openreview.net/forum?id=6PlfDcC0PM&noteId=CS2pUvT0D8) · [Accept](https://openreview.net/forum?id=6PlfDcC0PM&noteId=LeM6e3c87W)

## Which sparsity choice gets the faster backend?

MoESQ co-designs a compressed expert and its execution path. Equations 2–5, pp. 4–5 let each group mix six legal choices of two adjacent pairs, refine the latent values under simulated quantization and export one pattern. The router-weighted objective squares the gating coefficient through the norm and fits whole experts independently. It omits cross terms in the squared error of the routed sum. The B200 kernel accommodates unequal token counts and consumes packed weights at 2.75 bits per original expert weight including metadata and scales (pp. 14–15). Only routed feedforward experts get this treatment.

[UU9f](https://openreview.net/forum?id=6PlfDcC0PM&noteId=3ZBnZ05TXj) traces mask learning and router weighting to MaskLLM and MoEQuant, then isolates an overlooked comparator. On Qwen3-30B (Tables 1 and 5), the SGPTQ initializer scores 61.09. Refining values with its mask frozen gets 64.44. Joint refinement reaches 65.44. Most of the 4.35 points can already be obtained without changing a mask. The missing control learns a mask and then adjusts values for the same total budget. Appendix B charges ten epochs on 8,192 sequences beyond 512 for initialization. The reviewer also calculates that the cost relative to dense NVFP4 grows from 2.69 points on Kimi to 6.93 on Qwen3-30B, where the kernel advantage shrinks.

[mPbR](https://openreview.net/forum?id=6PlfDcC0PM&noteId=7SDJPFVxBk) and UU9f both ask to give pruning the faster dense NVFP4 path. Table 3 has REAP ahead on accuracy and storage at 80.77 and 2.25 bits versus 79.21 and 2.75. Its slower INT4 W4A16 path confounds the throughput comparison. mPbR wants two pruning levels to separate matching sparsity from matching bytes, and asks about initializing directly from MXFP4. Kimi’s reference here is INT4.

[rwqE](https://openreview.net/forum?id=6PlfDcC0PM&noteId=p9MdUrp3DC) requests dense NVFP4 reasoning scores, peak utilization and whole-model memory. Table 2 compares different sparse methods against original Kimi. Table 10’s energy test uses a B300. Table 12 shows extra cache capacity, while the test’s 256k tokens fit every backend. Report total resident bytes and useful throughput when a backend actually runs out of room.

The [chair](https://openreview.net/forum?id=6PlfDcC0PM&noteId=CS2pUvT0D8) reports new matched-storage evidence favoring pruning plus dense NVFP4 at moderate compression, a role for combining both sparsity types at high compression, and split reviewer reactions. No replies or reviewer updates are archived. These are chair attributions only. Acceptance supports taking the execution path seriously. Keep the 4.03× latency ratio over Marlin separate from 7.3 to 6.2 seconds against dense NVFP4. Page 10 discloses author AI use for figures, code, editing and references.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [UU9f](https://openreview.net/forum?id=6PlfDcC0PM&noteId=3ZBnZ05TXj) | 80 | substantive | Reconstructs the gains across separate ablation tables and designs a hardware-matched rival. The trend across models confounds size with architecture. |
| [mPbR](https://openreview.net/forum?id=6PlfDcC0PM&noteId=7SDJPFVxBk) | 70 | substantive | Distinguishes matching pruning fraction from matching packed bytes. The proposed initialization transfer remains untested in this copy. |
| [rwqE](https://openreview.net/forum?id=6PlfDcC0PM&noteId=p9MdUrp3DC) | 60 | substantive | Spots the missing dense reasoning control and separates cache room from full memory. Gives no utilization estimate. |

<!-- checked pages=1-21 reviews=all discussion=all -->
