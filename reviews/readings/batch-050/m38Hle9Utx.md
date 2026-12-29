# NeuroRVQ — Multi-Scale EEG Tokenization for Generative Large Brainwave Models

Coverage | Paper: pp. 1–20, all extracted text including references, through the ECG and EMG captions in Appendix H | Reviews: 3/3 | Discussion: 15/15 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · m38Hle9Utx](https://openreview.net/pdf?id=m38Hle9Utx) · [Reject](https://openreview.net/forum?id=m38Hle9Utx&noteId=KZIToNh4Ae)

## Does reconstructing more detail give a better training target?

This is tokenization of EEG, distinct from compressing model weights. The proposed explanation is that losing high frequencies impoverishes the target for masked prediction. [Sections 3–4, pp. 3–6](https://openreview.net/pdf?id=m38Hle9Utx#page=3) use four convolutional scales, shared attention and eight residual codebooks per scale. The decoder trains against log amplitude, circular phase, temporal error and quantization loss. [Appendix A, p. 14](https://openreview.net/pdf?id=m38Hle9Utx#page=14) makes the seam at ±π concrete. Its chord-distance example illustrates why raw angle MSE is poor, while Eq. 6 uses directional agreement and a soft norm penalty. The latter encourages unit length without guaranteeing it.

[Tables 1–3, p. 8](https://openreview.net/pdf?id=m38Hle9Utx#page=8) show substantial reconstruction gains even against LaBraM retrained on matching data. Motor raw MSE falls from 1.893 to 0.090 and memory from 1.880 to 0.084. Yet matched downstream balanced accuracy in [Table 8, p. 17](https://openreview.net/pdf?id=m38Hle9Utx#page=17) improves by 13 points on motor and only 0.8 on memory. Nearly identical proportional reconstruction gains coexist with markedly different task gains. That is the explanatory puzzle. [Page 9](https://openreview.net/pdf?id=m38Hle9Utx#page=9) discloses author LLM assistance with grammar and clarity.

## Which objections changed?

- [maKs](https://openreview.net/forum?id=m38Hle9Utx&noteId=cTuJrRMCzv) liked the domain motivation but questioned long training, subject diversity, scale and penalty choices, tokenizer and large-model baselines, zero-shot use and code. [Authors](https://openreview.net/forum?id=m38Hle9Utx&noteId=MZOxZjkQPI) cite validation behavior, label the four scales heuristic, report evaluation counts from 14 to 103 subjects and distinguish intracranial baselines and supervised classification from reconstruction. Pretraining subject counts and a sensitivity sweep remain unclear. [maKs explicitly raised the score](https://openreview.net/forum?id=m38Hle9Utx&noteId=kytgSEQEjn) without stating a new number. [Authors later](https://openreview.net/forum?id=m38Hle9Utx&noteId=HHW91utek7) report adding MIRepNet and preparing a repository conditional on acceptance.
- [n4Y3](https://openreview.net/forum?id=m38Hle9Utx&noteId=HZhQdX7uMP) identified BrainOmni and BrainCodec as closer RVQ precedents, questioned benchmark comparability and treated the branches as an implicit ensemble. The [reply](https://openreview.net/forum?id=m38Hle9Utx&noteId=l4istoQ6lv) explains shared modeling and combined decoding, retraining LaBraM and a common fine-tuning benchmark. The [additional comparison](https://openreview.net/forum?id=m38Hle9Utx&noteId=LrBIfMu39r) adds a motor baseline. Multiple branches are not independently trained voters, but cost still requires matching. Cross-paper visual comparisons in the [novelty argument](https://openreview.net/forum?id=m38Hle9Utx&noteId=B04VHVtSbq) cannot isolate the new loss.
- [gbAW](https://openreview.net/forum?id=m38Hle9Utx&noteId=WVLARQm4g8) misidentifies examples of downstream tasks but asks useful questions about overlapping scales, fidelity, subject variance, masking, efficiency and transfer. [Authors](https://openreview.net/forum?id=m38Hle9Utx&noteId=e0bktqTnGB) distinguish spatial mixing from temporal kernels and give ERP results with fold dispersion. [Part two](https://openreview.net/forum?id=m38Hle9Utx&noteId=z2UIeXqcd8) reports a 50% mask rate. [The later extension](https://openreview.net/forum?id=m38Hle9Utx&noteId=S7yRg85tBg) and [Appendix H](https://openreview.net/pdf?id=m38Hle9Utx#page=18) use separate training on ECG and EMG, even changing kernels and codebook depth for EMG. The examples demonstrate adaptability. They leave zero-shot transfer, equal compute, subject-level differences and scale selectivity open. A willingness to reconsider is the only reviewer signal of a possible increase here.

The [chair](https://openreview.net/forum?id=m38Hle9Utx&noteId=U1qPIrdpe3) valued the added evidence but saw limited innovation. The [authors’ scope account](https://openreview.net/forum?id=m38Hle9Utx&noteId=TxUhTcKVm5) and [updated benchmark](https://openreview.net/forum?id=m38Hle9Utx&noteId=ZOpRf1Gp0I) help date the five columns in revised Table 4 despite the four-task text. Check subject and recording IDs before accepting complete pretraining exclusion. [Table 7](https://openreview.net/pdf?id=m38Hle9Utx#page=16) and Section 5.3 both involve Schalk’s PhysioNet resource, potentially different runs.

## What would make the integration explanatory?

Four scales do not by themselves establish separation into the five reported bands. First map branch responses to controlled frequencies. Then keep the backbone, pretraining steps and nominal rate fixed at 32 × 13 = 416 index bits per patch before entropy coding. Cross a single-scale versus multiscale encoder with raw versus circular phase training. Measure per-band error and paired downstream gains on identical held-out subjects, alongside wall time. If the new loss accounts for the gain on both encoders, the insight belongs to the objective. If only the combination recovers a task-relevant band, the interaction earns a more specific claim.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer maKs](https://openreview.net/forum?id=m38Hle9Utx&noteId=cTuJrRMCzv) | 70 | substantive | Relates exposure and subject diversity to generalization and confirms a change of mind. No new numerical rating or itemized update. |
| [Reviewer n4Y3](https://openreview.net/forum?id=m38Hle9Utx&noteId=HZhQdX7uMP) | 70 | substantive | Identifies two close RVQ designs and the compute consequence of multiple token streams. Ensemble terminology overstates independence. |
| [Reviewer gbAW](https://openreview.net/forum?id=m38Hle9Utx&noteId=WVLARQm4g8) | 50 | mixed | Suggests cross-modality and variance checks, but substitutes illustrative applications for the measured tasks and leaves perceptual quality undefined. |

Additional thread records · [Authors 7](https://openreview.net/forum?id=m38Hle9Utx&noteId=Wsi85mNv1i) · [Authors 10](https://openreview.net/forum?id=m38Hle9Utx&noteId=90GofJsIBX) · [Authors 11](https://openreview.net/forum?id=m38Hle9Utx&noteId=AV53WXsHID) · [Authors 12](https://openreview.net/forum?id=m38Hle9Utx&noteId=dket916nU8)

<!-- checked pages=1-20 reviews=all discussion=all -->
