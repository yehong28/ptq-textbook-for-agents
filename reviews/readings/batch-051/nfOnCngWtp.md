# Perceptual Neural Video Compression with Video Variational AutoEncoder at Low Bitrates
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 5/5 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=nfOnCngWtp) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=nfOnCngWtp&noteId=T6I44lfRtl)

## Which boundary is expensive to protect?

This is a trained video codec. The scalar quantization is of the content sent through a bitstream. Its relevance to model PTQ is the experimental design for compression, especially judging the price of protecting a subset of positions.

The authors target below 0.03 bits per pixel, where plausible texture can be preferable to a blurry minimum-MSE reconstruction. [Sections 3.1–3.2](https://openreview.net/pdf?id=nfOnCngWtp#page=5) encode nine frames jointly using a causal video VAE trained with squared and perceptual loss. A second transform, hyperprior and space-channel model compress the quantized latents. The authors train that stage with the VAE frozen, then fine-tune everything with a rate penalty for both latent streams. No explicit motion field is transmitted. At [group boundaries](https://openreview.net/pdf?id=nfOnCngWtp#page=7) two groups encode the same frame and average the reconstructions. Neighboring groups can run independently through most of the codec, but finalizing the shared frame requires both outputs.

[Table 1](https://openreview.net/pdf?id=nfOnCngWtp#page=8) is the most useful evidence. The three before/after bitrate pairs are 0.0198/0.0217, 0.0093/0.0102 and 0.0056/0.0061. The absolute overhead is small, yet **the relative increase is 8.9–9.7%**. At the middle point the flow discrepancy falls from 1.10 to 0.909 and the temporal LPIPS discrepancy from 0.100 to 0.088. That is also the largest reduction in both columns, so the text's claim that the improvement grows with bitrate needs qualification. The missing control spends those same extra bits on nonoverlapping groups.

[Table 2](https://openreview.net/pdf?id=nfOnCngWtp#page=9) gives the CV-VAE variant a −64.81% FID-based BD-rate relative to DCVC-FM at only 1.48 decoded frames/s. LeanVAE yields −39.54% at 24.04 frames/s. These are separate operating points. [Appendix B](https://openreview.net/pdf?id=nfOnCngWtp#page=14) acknowledges weaker LPIPS on MCL-JCV. FID and KID compare distributions, so their improvement cannot establish that a particular detail matches the source. The appendix describes half-speed video demonstrations, which were outside this text reading. [Appendix E](https://openreview.net/pdf?id=nfOnCngWtp#page=15) discloses author LLM polishing.

## Five reports without a rebuttal

- [8vdS](https://openreview.net/forum?id=nfOnCngWtp&noteId=j1X8wOv2kn) identifies prior joint spatiotemporal coding and entropy modeling, naming MAGVIT-v2, DHVC and GiVIC, and asks for distortion training, higher rates and component timing. The report also credits sweeps of blend weight and perceptual losses. Neither appears in the archived text. Page 8 fixes θ at 0.5. The independent prior-art question remains useful even after discarding the erroneous praise.
- [FWxT](https://openreview.net/forum?id=nfOnCngWtp&noteId=YyEKrxHfgw) questions operating points near 0.03 bpp, mixed LPIPS evidence and objective matching for distortion-oriented baselines. The request for overlap length, θ and training-stage controls stands. An alternative backbone **was** tried in Table 2, though equal-compute training and convergence remain unreported.
- [zWCo](https://openreview.net/forum?id=nfOnCngWtp&noteId=ytcvM0gbrH) spots a repeated symbol for group index and temporal length. With T = 9 and temporal reduction four, the latter is three independent of group index. [Appendix A](https://openreview.net/pdf?id=nfOnCngWtp#page=14) confirms equal channel counts for L, Y and Z, so Figure 7 cannot isolate the initial representation width from the entropy bottleneck. Transform depth relative to the hyperprior, the specific training perceptual metric, comparative PSNR and additional rate points remain open.
- [apEs](https://openreview.net/forum?id=nfOnCngWtp&noteId=vn3FLtw1Zw) questions novelty over 3D extensions of image codecs, asks for DISTS and PSNR and challenges a BD-rate estimate from three points. The B-frame analogy raises a better question than architectural resemblance. How much buffering and future context does each codec actually use? If the whole group must arrive first, at 24 fps the first frame waits eight frame periods, about 333 ms, before compute.
- [R79P](https://openreview.net/forum?id=nfOnCngWtp&noteId=keXxDPASNe) values group coding and the channel study but asks for group length, overlap, blending, fidelity and rare or extended motion tests. Strong claims of consistent LPIPS superiority go beyond the authors' own MCL-JCV caveat.

The [chair](https://openreview.net/forum?id=nfOnCngWtp&noteId=jz9cliZ73U) emphasizes weak differentiation and incomplete evaluations, with scores ranging from 2 to 6. No author answer resolves the conflicting ablation descriptions.

## Textbook experiment

At fixed bytes and startup delay, compare no overlap, retransmission, and an equal budget allocated to high-motion frames. Plot errors by distance to a group boundary and stratify cuts, repeated textures and rare objects. A reduction confined to transitions supports the boundary mechanism. A uniform benefit could instead come from paying for extra information. The same comparison applies when a KV codec stores recent or boundary tokens at high precision.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [8vdS](https://openreview.net/forum?id=nfOnCngWtp&noteId=j1X8wOv2kn) | 40 | mixed | Names relevant prior-art candidates and separates the two speed regimes. Crediting two missing sweeps is a specific source-grounding failure, with cause unknown. |
| [FWxT](https://openreview.net/forum?id=nfOnCngWtp&noteId=YyEKrxHfgw) | 60 | mixed | Questions the low-rate interval and correctly identifies missing overlap controls. Overlooks the second backbone in Table 2. |
| [zWCo](https://openreview.net/forum?id=nfOnCngWtp&noteId=ytcvM0gbrH) | 70 | substantive | Tracks the repeated temporal index and the coupled channel counts into a concrete alternative explanation of Figure 7. Its visual reading still needs an independent width sweep. |
| [apEs](https://openreview.net/forum?id=nfOnCngWtp&noteId=vn3FLtw1Zw) | 70 | substantive | Connects future context, group delay and comparator fairness. The analogy to B-frames requires actual coding schedules to establish. |
| [R79P](https://openreview.net/forum?id=nfOnCngWtp&noteId=keXxDPASNe) | 60 | mixed | Connects group and blend settings to redundancy and rare events. Its broad LPIPS appraisal omits the MCL-JCV exception. |

<!-- checked pages=1-15 reviews=all discussion=all -->
