# Learning Discrete Representations to Understand and Predict Tissue Biology

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 6 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=D8eDzS4pex#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=D8eDzS4pex) · [Chair](https://openreview.net/forum?id=D8eDzS4pex&noteId=F4B59TKhus) · [Reject](https://openreview.net/forum?id=D8eDzS4pex&noteId=IRqw2LCvma)

## A representation, an interpolation result and a much larger inference

SQUINT seeks interpretable, reusable identifiers for recurring spatial neighborhoods. A masked graph autoencoder assigns each cell a discrete code. Its expression target aggregates a cell and its neighbors (Eqs. 4–5, Fig. 2, pp. 4–5). Predicting a neighborhood aggregate, reconstructing an individual missing observation, and generating a new tissue imply different evaluation criteria. Section 5.1 measures the first in three missing patches within a section while training on the surrounding section and other sections. Table 2’s Pearson correlations cannot establish the other two.

## Audit criticisms individually

- [AdAr](https://openreview.net/forum?id=D8eDzS4pex&noteId=Ls4Yz2uJJc) questions priority, dataset reporting, oversmoothing, memory and the two-layer input network. The [authors](https://openreview.net/forum?id=D8eDzS4pex&noteId=lGSLzF4DXA) distinguish missing genes with paired data from entire unseen patches without references and narrow the novelty language. The added layer comparison improves brain discrepancy from 0.0935 with one layer to 0.0395 with two. Graph diameter alone does little to establish that local averaging preserves distinctions of interest.
- [Fxmk](https://openreview.net/forum?id=D8eDzS4pex&noteId=n0iKDQhr3T) catches an important dependence on the split even while attributing MSE, SSIM and an MSSIM loss to the paper incorrectly. The [reply](https://openreview.net/forum?id=D8eDzS4pex&noteId=2KzcvsL9Hz) reports skin discrepancy of 0.0129 on random cells versus 0.0927 on contiguous patches, over sevenfold worse. Neighboring training data provide very different information. This comparison leaves whole-section transfer untested. Zero masking also performs worse, though pp. 18–19 explain a special penalty for all-zero predictions. [Reported utilization above 95%](https://openreview.net/forum?id=D8eDzS4pex&noteId=4ppmfT19nZ) during training addresses dead codes while leaving stability across retraining and the 50 versus 5,000 code choice largely open.
- [DTxe](https://openreview.net/forum?id=D8eDzS4pex&noteId=OBdlGGG54b) questions the contribution over existing quantizers, the middle-depth performance drop, registration, platform coverage and scalability. The [reply](https://openreview.net/forum?id=D8eDzS4pex&noteId=JNiqZWignP) corrects the assertion that MERFISH is absent and reports memory and times for three datasets. Table 3 (p. 17) leaves million-cell scaling unresolved. Section 5.2 holds out cells at every level and ranks genes by correlation on all cells before reporting top subsets (p. 7). This is a selected summary with test information in the ranking.
- [yXRW](https://openreview.net/forum?id=D8eDzS4pex&noteId=Au1iwxezhh) highlights a comparator unable to score location-specific correlation, missing comparisons beyond 2D, sparse ablations, relevant prior work and unsupported batch correction. [The response](https://openreview.net/forum?id=D8eDzS4pex&noteId=iUgzgpPSo2) withdraws the last claim. Its [comparison of inputs and objectives](https://openreview.net/forum?id=D8eDzS4pex&noteId=VDBLNp6WP4) explains mismatches and missing GeST code but leaves the requested simple interpolation baseline open.

The [chair rejects](https://openreview.net/forum?id=D8eDzS4pex&noteId=F4B59TKhus) primarily over comparison quality and validation. The chair’s projected scores supply no direct reviewer updates. The deeper issue on pp. 8–10 is selection. Although training withheld clinical labels, the score selects the five most frequent codes in the single high-risk individual before contrasting that person with one other. Multiple sections and many cells cannot supply independent patient replication. Changes in model assignments after an input edit likewise establish sensitivity only. Retain these as exploratory descriptions. Page 19 discloses AI-assisted coding and text polishing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [AdAr](https://openreview.net/forum?id=D8eDzS4pex&noteId=Ls4Yz2uJJc) | 60 | mixed | Identifies an unsupported layer choice and asks for peak memory on the largest task. The suggested comparator receives different information. |
| [Fxmk](https://openreview.net/forum?id=D8eDzS4pex&noteId=n0iKDQhr3T) | 60 | mixed | Connects patch adjacency to interpolation and notices a hundredfold codebook change. Misattributes several metrics and a loss, weakening that portion of the assessment. |
| [DTxe](https://openreview.net/forum?id=D8eDzS4pex&noteId=OBdlGGG54b) | 50 | mixed | Connects the middle-section dip to unresolved registration, but misidentifies the measured platforms and does not distinguish hypothesized causes of the dip. |
| [yXRW](https://openreview.net/forum?id=D8eDzS4pex&noteId=Au1iwxezhh) | 70 | substantive | Reads absent table entries as a task mismatch, proposes simple interpolation and identifies a withdrawn batch-correction claim. Several literature comparators address different endpoints. |

<!-- checked pages=1-19 reviews=all discussion=all -->
