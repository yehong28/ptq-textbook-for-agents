# Understanding Generative Recommendation with Semantic IDs from a Model-scaling View

Coverage | Paper: pp. 1–30 of 30 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=EjfzChLkHO#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=EjfzChLkHO) · [Chair](https://openreview.net/forum?id=EjfzChLkHO&noteId=EVfziA2o4R) · [Reject](https://openreview.net/forum?id=EjfzChLkHO&noteId=z9uHkbfNWO)

## Which part has stopped improving?

TIGER predicts short sequences of semantic identifiers (SIDs) computed from text embeddings with residual quantization. The comparison model adapts Qwen3 with LoRA to predict product titles directly. Both decode through a catalog trie (pp. 4–8, 18–19). Across three Amazon categories, the scratch recommender improves until roughly 13M parameters. Enlarging the frozen text encoder or increasing codebook count and size beyond three by 256 brings little benefit. Injecting dense semantic embeddings improves recall more than adding interaction embeddings (Fig. 6, p. 7). That makes the interface worth investigating. It leaves open whether a more capable reader could use the original IDs.

## A disagreement resolved by crossing factors

[adPM](https://openreview.net/forum?id=EjfzChLkHO&noteId=9iTXFcOZ3W) objects to asymmetric model sizes and wants an explanation of saturation. A [scratch-model extension to 3B](https://openreview.net/forum?id=EjfzChLkHO&noteId=o2wo1hhpVG) addresses scale, prompting [a proposed move to decoder-only models](https://openreview.net/forum?id=EjfzChLkHO&noteId=j2PB3l0QAm). [The authors](https://openreview.net/forum?id=EjfzChLkHO&noteId=YjWdElzzkP) and their [alignment ablation](https://openreview.net/forum?id=EjfzChLkHO&noteId=qt9oIlfrVT) give a more useful breakdown for Beauty.

* Hold Qwen3-8B fixed and change the encoder producing SIDs from 77M to 11B. Recall@5 changes from 0.0405 to 0.0408.
* Keep SID inputs and enlarge the pretrained reader from 0.6B to 8B. Recall rises from 0.0356 to 0.0409 (also Table 7, p. 28).
* At 8B, adding SID-to-text alignment yields 0.0430. Pure text reaches 0.0475. Teaching the correspondence can help even if the ID already uniquely identifies an item.

[adPM stays at 4](https://openreview.net/forum?id=EjfzChLkHO&noteId=delbur7Re5), counting the growing hybrid as SID-based and noting the scratch decoder-only sweep ends at 88M. [mLTN](https://openreview.net/forum?id=EjfzChLkHO&noteId=IX0KVC9gQQ) asks many of the same questions, plus generalization, embeddings and speed. The authors supply [Steam and architecture results](https://openreview.net/forum?id=EjfzChLkHO&noteId=B1lwP4jqIz) and [alignment plus a proposed shorter output](https://openreview.net/forum?id=EjfzChLkHO&noteId=Z24RJnvLVo). Industrial scale remains open. [mLTN promises an increase](https://openreview.net/forum?id=EjfzChLkHO&noteId=LBSs9CdqNk). Only the [chair](https://openreview.net/forum?id=EjfzChLkHO&noteId=EVfziA2o4R) specifies 8, rejecting mainly on adPM and gVU9’s outstanding concerns.

## A good fit cannot name its terms

[gVU9](https://openreview.net/forum?id=EjfzChLkHO&noteId=X1tuf5vJSb) questions data volume, LoRA confounding and collaborator signals. [The authors](https://openreview.net/forum?id=EjfzChLkHO&noteId=yQ96TVWic7) correctly point to Fig. 8’s independent rank sweep and add a Beauty subsampling curve. [SASRec still improves](https://openreview.net/forum?id=EjfzChLkHO&noteId=qf1JwSGG8M) in the tested range. Diminishing gains from adding its features could also reflect less headroom.

[rLfN](https://openreview.net/forum?id=EjfzChLkHO&noteId=4NqvgZFiY2) elicits [title disambiguation and seed tests](https://openreview.net/forum?id=EjfzChLkHO&noteId=6pMjp6kLUf), [cross-validation, error bars and LIGER comparisons](https://openreview.net/forum?id=EjfzChLkHO&noteId=L3jAx1TLhE). Swapping both coefficient triples in Eq. 4 preserves predictions exactly. Naming them semantic and collaborative requires independent evidence. Also, Eq. 9 with Table 4’s Beauty parameters and 13 million yields about 0.452 against roughly 0.045 in Fig. 2. Resolve the units before extrapolating. Page 10 discloses author LLM language editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [rLfN](https://openreview.net/forum?id=EjfzChLkHO&noteId=4NqvgZFiY2) | 70 | substantive | Distinguishes interpolation from identification and checks the title-to-item mapping. Assumes character-level matching where the algorithm uses tokens. |
| [gVU9](https://openreview.net/forum?id=EjfzChLkHO&noteId=X1tuf5vJSb) | 60 | mixed | Questions whether data volume caps performance and which weights scale. Overlooks the independent LoRA sweep and overstates a conflict with SASRec. |
| [adPM](https://openreview.net/forum?id=EjfzChLkHO&noteId=9iTXFcOZ3W) | 80 | substantive | Clarifies the disputed module, updates after the larger sweep and returns to Appendix L and a competing taxonomy. The architectural explanation remains unproven. |
| [mLTN](https://openreview.net/forum?id=EjfzChLkHO&noteId=IX0KVC9gQQ) | 70 | substantive | Explicitly separates text encoder and recommender architecture, requests a platform control and revises the judgment. The follow-up leaves the industrial-scale concern open. |

<!-- checked pages=1-30 reviews=all discussion=all -->
