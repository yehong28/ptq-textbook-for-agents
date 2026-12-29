# SqueezeLLM — Dense and Sparse Quantization

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 13 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=pZhdz4oyzo#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=pZhdz4oyzo) · [Chair](https://openreview.net/forum?id=pZhdz4oyzo&noteId=QDZCTyPjZt) · [Reject](https://openreview.net/forum?id=pZhdz4oyzo&noteId=5B9FmjEFCw)

Also checked all 11 pages of text from the [separate supplement](https://openreview.net/attachment?id=pZhdz4oyzo&name=supplementary_material). It contains printed pp. 14–20 and repeated references numbered 10–13. Plot geometry is unavailable. GPT-4 serves as an experimental judge in §5.3. This concerns benchmark scoring only.

## Where does the sensitivity signal help?

SqueezeLLM targets single-batch decoding. It fits per-channel lookup tables with weights proportional to sampled squared gradients, stores selected sensitive and extreme weights separately in FP16, and distributes sparse work across GPU threads (§§3–4, pp. 3–6). The useful claim concerns the trade-off between storage traffic, reconstruction and computation in this workload. Table 3 (p. 9) gives 7B C4 perplexity 7.56 versus 7.08 in FP16, so the abstract's lossless language is too strong.

[U5Sb](https://openreview.net/forum?id=pZhdz4oyzo&noteId=S8sMKYJ8H4) asks if uniform quantization would also benefit from extracting exceptions and if sensitivity simply selects large weights. The [reply](https://openreview.net/forum?id=pZhdz4oyzo&noteId=eZLXpG0kXz) reports no direct correlation but gives no overlap distribution. It supplies an illuminating control to pair with [Table A.2, printed p. 16](https://openreview.net/attachment?id=pZhdz4oyzo&name=supplementary_material#page=3).

| LLaMA-7B three-bit C4 perplexity | Dense | With sparse exceptions |
| --- | ---: | ---: |
| Uniform per channel | 28.26 | 9.25 |
| Unweighted clustering | 18.08 | 7.61 |
| Sensitivity-weighted clustering | 7.75 | 7.56 |

The incremental benefit of weighting centroids falls from 10.33 to 0.05 once exceptions are handled. Sensitivity may still matter in selecting the exceptions. Hold the exception mask fixed to isolate centroid weighting, then change only the selection rule. [Table A.1](https://openreview.net/attachment?id=pZhdz4oyzo&name=supplementary_material#page=3) shows why the implementation matters. For 128 tokens on an A6000 the ordinary sparse kernel takes 3.9 seconds, the balanced one 1.7, dense alone 1.5 and full precision 3.2 (Table 3).

## A precise objection survives two replies

U5Sb also elicits [offline costs](https://openreview.net/forum?id=pZhdz4oyzo&noteId=G8po6HGIIE) including 292 GB peak for 65B gradient statistics and 120 minutes clustering on eight CPU systems. The [five-shot test](https://openreview.net/forum?id=pZhdz4oyzo&noteId=eZLXpG0kXz) uses Vicuna in place of requested LLaMA, and the AWQ comparison uses a substitute kernel. U5Sb then [questions Eq. 4](https://openreview.net/forum?id=pZhdz4oyzo&noteId=JhuSWCq7HI), [asks again](https://openreview.net/forum?id=pZhdz4oyzo&noteId=YxfZRmPazf) after a [weight versus activation explanation](https://openreview.net/forum?id=pZhdz4oyzo&noteId=C0vnSZqISc), and [pinpoints](https://openreview.net/forum?id=pZhdz4oyzo&noteId=8ZpSB3DxUT) what the [longer answer](https://openreview.net/forum?id=pZhdz4oyzo&noteId=TnI8ZZhLCj) still misses. Expanding loss in weight space motivates a weight Hessian. Replacing it with observed gradient outer products and dropping off-diagonals are separate assumptions. Test how well each approximation predicts actual loss changes.

[Ed31](https://openreview.net/forum?id=pZhdz4oyzo&noteId=0rNu561fXE) presses on nonuniform precedents, larger-model accuracy and hardware transfer. The [A100 results](https://openreview.net/forum?id=pZhdz4oyzo&noteId=o9rHZ1PjFr) cover linear kernels. [Ed31 remains unconvinced](https://openreview.net/forum?id=pZhdz4oyzo&noteId=Ot2AfztQjD) despite the [authors' reminder](https://openreview.net/forum?id=pZhdz4oyzo&noteId=PTuZo3l518). [sqPk](https://openreview.net/forum?id=pZhdz4oyzo&noteId=QyDieuFYZr) asks which parts are new. Replies distinguish [training sparsity and attention matrices](https://openreview.net/forum?id=pZhdz4oyzo&noteId=b0Ual2MgJ6) and [activation outliers](https://openreview.net/forum?id=pZhdz4oyzo&noteId=wr9LPCxxxW). [7Q1V](https://openreview.net/forum?id=pZhdz4oyzo&noteId=2PYhGVUc3b) welcomes the combination, requests fair treatment of ties and asks about merging adapters. The [authors](https://openreview.net/forum?id=pZhdz4oyzo&noteId=QXbWkRTxwO) leave merging open. The [chair](https://openreview.net/forum?id=pZhdz4oyzo&noteId=QDZCTyPjZt) cites missing revision, time measurements, Eq. 4 and prior work. Its unanimity claim conflicts with [7Q1V explicitly retaining an 8](https://openreview.net/forum?id=pZhdz4oyzo&noteId=q75Xvmf2Yv).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [U5Sb](https://openreview.net/forum?id=pZhdz4oyzo&noteId=S8sMKYJ8H4) | 80 | substantive | Obtains an informative control and repeatedly refines the derivation question down to precisely which matrix is approximated. The initial output-space analogy was unnecessarily restrictive. |
| [Ed31](https://openreview.net/forum?id=pZhdz4oyzo&noteId=0rNu561fXE) | 60 | mixed | Recognizes distinct families of nonuniform methods and asks for hardware transfer. The follow-up gives little consideration to the actual A100 measurements. |
| [sqPk](https://openreview.net/forum?id=pZhdz4oyzo&noteId=QyDieuFYZr) | 60 | mixed | Separates novelty of components from novelty of their combination. Some named precedents operate on very different objects. |
| [7Q1V](https://openreview.net/forum?id=pZhdz4oyzo&noteId=2PYhGVUc3b) | 60 | substantive | Identifies pruning precedents, tied baselines and a concrete adaptation problem. The positive update leaves adapter merging unresolved. |

<!-- checked pages=1-13 reviews=all discussion=all -->
