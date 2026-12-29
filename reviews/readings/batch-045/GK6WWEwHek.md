# Linguistic Properties and Model Scale in Brain Encoding — From Small to Compressed Language Models

Coverage | Paper: pp. 1–41 of 41 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 19 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=GK6WWEwHek#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=GK6WWEwHek) · [Chair](https://openreview.net/forum?id=GK6WWEwHek&noteId=bom9aER0jx) · [Reject](https://openreview.net/forum?id=GK6WWEwHek&noteId=zDf9doHcv6)

## A compression experiment as a scientific perturbation

Can two models with comparable scores on linguistic probes predict different brain responses? Nine people listened to narratives. For each layer, ridge regressions use short-context text features to predict voxel responses on a held-out story. The score divides each voxel’s correlation by estimated cross-participant predictivity before averaging (pp. 4–7, 14–16). This is a normalized correlation. It cannot be read directly as the percentage of variance explained. The denominator preserves ordering within a voxel but reweights voxels when averaged. Appendix H discloses ChatGPT language editing.

## What the reviewers changed

[wmV2](https://openreview.net/forum?id=GK6WWEwHek&noteId=imGbgHyUwR) challenges the neuroscience rationale, narrow cohort and scaling claim. The authors [recast precision as a perturbation](https://openreview.net/forum?id=GK6WWEwHek&noteId=kwtlzq5Vpl), [add reading in the same nine participants](https://openreview.net/forum?id=GK6WWEwHek&noteId=c5QzWevh09), [qualify the linguistic associations](https://openreview.net/forum?id=GK6WWEwHek&noteId=PsdWmgRNWT) and [defer alternative architectures](https://openreview.net/forum?id=GK6WWEwHek&noteId=it3ZtiTlfd). More time samples help individual fits without widening the population. AWQ and GPTQ change many properties together. Their divergence cannot identify discourse as a cause.

[xLFX](https://openreview.net/forum?id=GK6WWEwHek&noteId=xizr9MSnjW) requests uncertainty, layer selection, ceiling effects and interpretation. The replies cover [14B extensions and figures](https://openreview.net/forum?id=GK6WWEwHek&noteId=JFLhYab0G7), [normalization](https://openreview.net/forum?id=GK6WWEwHek&noteId=CdkK36cHXc), [layers and compression](https://openreview.net/forum?id=GK6WWEwHek&noteId=kKci4stHOa) and [chance versus paired comparisons](https://openreview.net/forum?id=GK6WWEwHek&noteId=rdYIN3CTjm). These distinguish three quantities. Figure 2 averages layers. The [scaling table](https://openreview.net/forum?id=GK6WWEwHek&noteId=p1EWl6bcdC) takes participant-specific maxima. The [regional analysis](https://openreview.net/forum?id=GK6WWEwHek&noteId=fAtLOYzsV2) selects a layer by mean performance. Use an independent validation story for selection and predefine an equivalence margin before concluding that 3B suffices.

[PMQK](https://openreview.net/forum?id=GK6WWEwHek&noteId=eZD0StjN2P) asks about model scope, other modalities, compression and reconstruction. [The model list](https://openreview.net/forum?id=GK6WWEwHek&noteId=OEQb9Mbq8G) mixes Qwen and Llama backbones within the distilled family. Temporal comparisons remain open. [Pruning](https://openreview.net/forum?id=GK6WWEwHek&noteId=2Olmcude0q) at 50% drops reported alignment from 0.830 to 0.608 for 1.5B versus 0.924 to 0.907 for 3B. Table 21 (p. 40) mislabels the former as 3B. The [decoding reply](https://openreview.net/forum?id=GK6WWEwHek&noteId=FZ10b8upgf) swaps 8B and 1B in prose. Table 18 (p. 36) gives BERT-F1 of 0.8252 for 3B and 0.8237 for 1B. Table 19’s repetitive examples call for a shuffled-input baseline.

[f24S](https://openreview.net/forum?id=GK6WWEwHek&noteId=SZvABNTVNr) requests direct comparisons and resource costs. After [size clarification](https://openreview.net/forum?id=GK6WWEwHek&noteId=l6YbbCJdhS) and [broader tests](https://openreview.net/forum?id=GK6WWEwHek&noteId=jDg8pST6mT), the reviewer [acknowledges missing Table 1 and promises an increase](https://openreview.net/forum?id=GK6WWEwHek&noteId=TfEwvyaXWY). The authors [add the requested plots](https://openreview.net/forum?id=GK6WWEwHek&noteId=2Sf9CTUXmV), still measuring GB alone. The [chair](https://openreview.net/forum?id=GK6WWEwHek&noteId=bom9aER0jx) praises the [revision](https://openreview.net/forum?id=GK6WWEwHek&noteId=VgPcghjDbV) but rejects on perceived impact. Revised scores there are forecasts.

## Check the added tests too

The [quantization results](https://openreview.net/forum?id=GK6WWEwHek&noteId=kIHjUNPxbQ) show Qwen-1.5B at 0.850 versus 0.848 for GPTQ, qualifying the blanket 5–7% loss. Table 10 (p. 32) reports infinite or enormous paired statistics for 8B. The [variability table](https://openreview.net/forum?id=GK6WWEwHek&noteId=ohA2aOZmxT) reports SD 0.0835 and SEM 0.0341 for Qwen-3B, implying about six observations under the usual formula. Reconcile the participant subsets and inspect paired values before relying on significance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [wmV2](https://openreview.net/forum?id=GK6WWEwHek&noteId=imGbgHyUwR) | 60 | substantive | Forces a scientific account of compression and separates language probes from causal evidence. Overstates the paper’s opposition to global scaling results. |
| [xLFX](https://openreview.net/forum?id=GK6WWEwHek&noteId=xizr9MSnjW) | 70 | substantive | Links normalization, layer choice and between-participant uncertainty to the specific AWQ claim. Leaves the tolerance for practical equivalence unspecified. |
| [PMQK](https://openreview.net/forum?id=GK6WWEwHek&noteId=eZD0StjN2P) | 60 | substantive | Connects the application to the reverse prediction problem and asks about temporal resolution. The additional modalities would answer distinct questions. |
| [f24S](https://openreview.net/forum?id=GK6WWEwHek&noteId=SZvABNTVNr) | 70 | substantive | Acknowledges a missed table after discussion and proposes a joint plot that the authors implement. The plot leaves runtime unresolved. |

<!-- checked pages=1-41 reviews=all discussion=all -->
