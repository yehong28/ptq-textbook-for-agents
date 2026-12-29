# StagQ — Constraint-Driven Multi-Precision Weight Quantization for LLMs

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 0/0 | Discussion: no archived chair report and no archived decision

[Manuscript](https://openreview.net/pdf?id=ON5TXcxeRu#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ON5TXcxeRu) · Chair · Decision unavailable

## The cost of serving more than one precision

The submission register records a desk rejection with no official review, discussion or decision note in the archive. These observations come from the manuscript. Page 10 details author AI assistance with conceptual framing, mathematics, implementation, analysis, writing and literature work. The authors attribute the central prefix property to themselves.

StagQ fits a shared grid for two through six bits. Refinement planes successively halve the step while retaining a single affine reconstruction per group. The sparse exceptions apply at every read. A weight held aside before fitting can change the reconstruction of every other weight, whereas correcting one residual after fitting cannot. On Phi-4 attention matrices the same selected entries remove 26.9% versus 6.2% of two-bit error depending on timing (pp. 3–6, 18). The midpoint proof assumes uniform density within each cell. Page 14 acknowledges the empirical violation and checks sensitivity to a single global step multiplier.

The strongest control for prefix cost is Table 9, p. 17. At approximately 2.35 logical bits per weight the dedicated Llama fit reaches 42.00 MMLU against 38.38 for XXS. At three bits the difference is just −0.03. Table 12, p. 19 also shows how changing value-projection grouping alone moves two-bit accuracy from 25.09 to 29.46 at the same rounded rate. Treat gains over AnyBCQ as complete-configuration comparisons. Llama and Phi settings used reported evaluation metrics in selection (p. 7).

## Trace the representation all the way to memory

The reported two-bit Llama rate undercuts AnyBCQ’s 2.38 logical bits, yet the real loader reads 2.47 because it reserves slots for unevenly distributed exceptions (pp. 7–8 and 12). Baseline physical traffic would be needed for a fair comparison. The encoder writes dense tensors and a converter repacks at load (pp. 10, 19–20). Batch-one synthetic timings omit guard space for feedforward projections and include asymmetric operator fusions in whole-model tests. Removing fusions at three bits leaves the new path trailing the fastest baseline on all three models (pp. 9, 17–19). A precise replication would time the same real checkpoints used for scoring at every precision, include the OLMo scale multiplication, and report switching latency as well as steady-state decode.

<!-- checked pages=1-20 reviews=all discussion=all -->
