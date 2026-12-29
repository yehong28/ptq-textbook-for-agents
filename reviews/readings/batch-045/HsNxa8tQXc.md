# DC-Gen — Post-Training Diffusion Acceleration with Deeply Compressed Latent Space

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 5 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=HsNxa8tQXc#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=HsNxa8tQXc) · [Chair](https://openreview.net/forum?id=HsNxa8tQXc&noteId=cHWbie0Gno) · [Reject](https://openreview.net/forum?id=HsNxa8tQXc&noteId=Keyau1lIsI)

## Separate the change that makes inference fast from the change that makes training work

Replace the latent autoencoder of a pretrained diffusion transformer. Moving from spatial compression eight and patch width two to compression 32 and patch width one quarters the visual token count. FLUX goes to compression 64 for 2K and 4K. The adaptation trains a new patch embedder against downsampled old embeddings, trains the output head with the embedder while freezing the backbone, then adds LoRA. A separate correction handles guidance-distilled velocity estimates (pp. 5–8, 16). Appendix A.1 discloses author LLM polishing.

[Zszk](https://openreview.net/forum?id=HsNxa8tQXc&noteId=SQsGjXq9h1) asks whether the autoencoder deserves the speed credit, predicts a gradient explosion from the collapse curve and asks for decoder costs. [The authors](https://openreview.net/forum?id=HsNxa8tQXc&noteId=W4RqjHGELm) report a gradient spike around step 16K for SANA-1.6B (Fig. 19, p. 27), yet FLUX loses quality without collapsing. The spike supports a local diagnosis. It leaves room for other causes or recipes. The H100 breakdown also changes the headline. Including autoencoder decoding turns 213.81 versus 4.04 seconds into 219.39 versus 4.99, about **44×**. The separate 138× on the 5090 includes SVDQuant and elimination of CPU offload (Table 6, p. 15).

## Which alternative explains the recovery?

[UuTi](https://openreview.net/forum?id=HsNxa8tQXc&noteId=pvHIKq82Vo) recognizes staged training from vision-language models and proposes learning-rate decay or delayed LoRA. [The reply](https://openreview.net/forum?id=HsNxa8tQXc&noteId=9pDMSUYcn4) clarifies fixed prompts, regenerated positional embeddings and the output loss. Patch alignment takes only 0.084 H100 GPU-days for FLUX while output alignment takes 9.708 and final tuning 28.417. The 512-pixel SANA FID moves from 258.50 direct to 11.61 with gradual LoRA and 5.10 with DC-Gen. FLUX moves from 15.78 to 15.90 to 13.30 (Tables 8–9). A strong training control changes the estimated magnitude dramatically.

[UXr9](https://openreview.net/forum?id=HsNxa8tQXc&noteId=VmzQ7ReLTX) asks why align at the patch interface, raises teacher artifacts and doubts adaptation without the original training recipe. [The authors](https://openreview.net/forum?id=HsNxa8tQXc&noteId=LHOfkaj95U) report a best alternative latent alignment FID of 15.27 against 13.30 and clarify access to released weights. Synthetic data can still transmit artifacts. The timing disclosure answers training cost better than arguing about the definition of post-training.

## Evaluate the risk at its operating point

[mkD3](https://openreview.net/forum?id=HsNxa8tQXc&noteId=KxgbAZEpkn) asks if high-frequency detail survives downsampling. [The answer](https://openreview.net/forum?id=HsNxa8tQXc&noteId=OJixAwuzl6) adds 1K human comparisons and 4K CLIP and aesthetic results. Reconstruction examples use compression 32 (Fig. 17). A human 4K crop comparison at compression 64 would test the specific failure. FLUX lacks native 4K support. The adapted Diffusion-4K comparison at 20 steps is 23.76 versus 4.04 seconds (Table 3, p. 10), a different reference again. The [chair](https://openreview.net/forum?id=HsNxa8tQXc&noteId=cHWbie0Gno) rejects largely on novelty after a split panel. No reviewer follow-up establishes how the [revision](https://openreview.net/forum?id=HsNxa8tQXc&noteId=7jCgXBdhM3) changed opinions.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [UuTi](https://openreview.net/forum?id=HsNxa8tQXc&noteId=pvHIKq82Vo) | 70 | substantive | Transfers another field’s adaptation recipes and elicits concrete controls and stage budgets. Comparable training cost across all controls remains unclear. |
| [mkD3](https://openreview.net/forum?id=HsNxa8tQXc&noteId=KxgbAZEpkn) | 60 | substantive | Identifies a frequency-specific failure that coarse image metrics could miss. Assumes low reconstruction quality before a resolution-matched test. |
| [Zszk](https://openreview.net/forum?id=HsNxa8tQXc&noteId=SQsGjXq9h1) | 70 | substantive | Predicts an observable training failure and separates adaptation credit from decoding costs. The original freeze-only description misses the embedding target. |
| [UXr9](https://openreview.net/forum?id=HsNxa8tQXc&noteId=VmzQ7ReLTX) | 60 | mixed | Proposes directly adapting the autoencoder, leading to a useful comparison. Assumes post-training means zero cost and matching quality requires original recipe access. |

<!-- checked pages=1-27 reviews=all discussion=all -->
