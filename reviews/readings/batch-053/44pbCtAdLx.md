# I-LLM — Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models

Coverage | Paper: pp. 1–21 of 21 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 21 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=44pbCtAdLx#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=44pbCtAdLx) · [Chair](https://openreview.net/forum?id=44pbCtAdLx&noteId=P2tUiOn4lw) · [Reject](https://openreview.net/forum?id=44pbCtAdLx&noteId=O7iULxXmQU)

## Where does integer inference actually help?

I-LLM tries to keep activations in integer form across operator boundaries. Fully-Smooth Block Reconstruction (FSBR) balances channels across linear layers and gated nonlinearities. Dynamic matrix multiplication requantizes a wide accumulator with token-dependent scales represented by two eight-bit numbers. Exponentiation, softmax and normalization acquire integer substitutes. W4A4 describes the linear operations. Nonlinear activations can still use eight bits (pp. 5–8).

Table 6 (p. 10) is striking. With unclipped integer softmax the W4A4 LLaMA-7B WikiText2 perplexity reaches 7,360,945. All five tested clipping thresholds from 10 to 20 yield 9.15–9.23. Limiting the range matters far more than the particular choice of 15. Compare this with a genuine end-to-end trade-off. For 2,048 tokens on LLaMA-2-7B, Table 4 gives 649 ms at FP16, 314 for conventional W4A4 and 260 for I-LLM W4A4. The corresponding FP16 and I-LLM perplexities in Table 2 are 5.47 and 10.44. The much closer 5.68 belongs to W6A6. Keep speed and quality attached to the same precision.

## The repository check changes what can be verified

[Ge8G](https://openreview.net/forum?id=44pbCtAdLx&noteId=IrQuAl33l3) traces the apparent OmniQuant implementation to specific code paths and asks how equal bit widths save different amounts of weight memory. [The authors](https://openreview.net/forum?id=44pbCtAdLx&noteId=MVctq88Soa) confirm that company policy withheld the integer kernels and that the earlier count omitted the embedding and head. Even revised Table 4 gives running memory of 16.22 and 3.74 G for LLaMA-3-8B, a ratio of 4.34 against the printed 3.03. The [training](https://openreview.net/forum?id=44pbCtAdLx&noteId=7F8lO77iwD), [balancing](https://openreview.net/forum?id=44pbCtAdLx&noteId=8V1ekiifg9) and [sigmoid explanations](https://openreview.net/forum?id=44pbCtAdLx&noteId=j0Z7H1uUyZ) help. For x′ = sx, the modified sigmoid must evaluate σ(x′/s) = σ(x). Equation 2 still confuses the arguments. The [scope clarification](https://openreview.net/forum?id=44pbCtAdLx&noteId=ery45ZAkto) and [recap](https://openreview.net/forum?id=44pbCtAdLx&noteId=4IYHuBFxZw) also sit uneasily with the subset language on p. 6.

[HVvu](https://openreview.net/forum?id=44pbCtAdLx&noteId=KLestrYrQy) pushes past [motivation](https://openreview.net/forum?id=44pbCtAdLx&noteId=M8L3BzXZUN) and [novelty](https://openreview.net/forum?id=44pbCtAdLx&noteId=mEsVBZGLzo) to isolate the cost of dynamic scaling. The [A6000 CUTLASS comparison](https://openreview.net/forum?id=44pbCtAdLx&noteId=Yuvy4Yi7Q0) reports median timings over 100 runs, with 2.49× dynamic versus 2.53× static speedup and 9.1 versus about 200 perplexity. The 9.1 agrees with Table 2’s **first** LLaMA generation despite the reply naming the second. The [metadata comparison](https://openreview.net/forum?id=44pbCtAdLx&noteId=Wc7fk6wsfI) finds small performance differences, while QServe uses W4A8. The [recap](https://openreview.net/forum?id=44pbCtAdLx&noteId=2viqd69SSI) leaves the OPT discrepancy speculative.

[oGix](https://openreview.net/forum?id=44pbCtAdLx&noteId=p5XkS9aFTs) questions token variability, operator cost and novelty. The [technical distinctions](https://openreview.net/forum?id=44pbCtAdLx&noteId=UnryL1BWGi), [comparisons](https://openreview.net/forum?id=44pbCtAdLx&noteId=jgrEsfudwb) and [explanations](https://openreview.net/forum?id=44pbCtAdLx&noteId=P8TQl4Jvhw) leave SpinQuant and NN-LUT untested. [oGix raises the score](https://openreview.net/forum?id=44pbCtAdLx&noteId=MzbB1xEGuh) in HVvu’s thread but discounts the expanded evaluation. Tables 7–8 contain component timings, though they do not isolate each extra operation. [Table R2-2](https://openreview.net/forum?id=44pbCtAdLx&noteId=Nifcc8LyL6) labels its benchmarks MMLU and HumanEval despite the [authors](https://openreview.net/forum?id=44pbCtAdLx&noteId=a6FdBfa2Ky) and [rejecting chair](https://openreview.net/forum?id=44pbCtAdLx&noteId=P2tUiOn4lw) naming GSM8K.

[UDtp](https://openreview.net/forum?id=44pbCtAdLx&noteId=xq1FeNi4xX) questions PTQ status and approximation quality. [Calibration](https://openreview.net/forum?id=44pbCtAdLx&noteId=tREhus6TWX), [approximation details](https://openreview.net/forum?id=44pbCtAdLx&noteId=yBmeleRGj8), [optimization steps](https://openreview.net/forum?id=44pbCtAdLx&noteId=LZXNiTBSpi) and [recap](https://openreview.net/forum?id=44pbCtAdLx&noteId=adx5564IlX) distinguish fitting auxiliary parameters on 128 sequences from retraining model weights. [Hjwd](https://openreview.net/forum?id=44pbCtAdLx&noteId=rITsZPMCBF) suggests pruning and mixed precision, [left open](https://openreview.net/forum?id=44pbCtAdLx&noteId=svTrJMrotP).

A practical replication check is to send a balanced pair of opposite signs through RMS normalization. Algorithm 4, line 23 (p. 16) appears to square a sum where the sum of squares is needed. The pair separates the formulas immediately. The extracted pseudocode alone cannot establish what the withheld kernel does.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Ge8G](https://openreview.net/forum?id=44pbCtAdLx&noteId=IrQuAl33l3) | 80 | substantive | Checks repository paths, derives incompatible sigmoid arguments and elicits an accounting correction. Cannot inspect the withheld code. |
| [HVvu](https://openreview.net/forum?id=44pbCtAdLx&noteId=KLestrYrQy) | 70 | substantive | Separates scale storage, token adaptation and execution baseline and identifies anomalous OPT values. The suggested serving comparison changes precision. |
| [oGix](https://openreview.net/forum?id=44pbCtAdLx&noteId=p5XkS9aFTs) | 60 | mixed | Contrasts token and channel plots and revisits operator overhead, but discounts real additions to the evidence. |
| [UDtp](https://openreview.net/forum?id=44pbCtAdLx&noteId=xq1FeNi4xX) | 60 | mixed | Asks which quantities are learned and how integer approximations are justified. Infers too much from the presence of optimization. |
| [Hjwd](https://openreview.net/forum?id=44pbCtAdLx&noteId=rITsZPMCBF) | 50 | superficial | Offers two plausible extensions without identifying where the current quality or efficiency evidence fails. |

<!-- checked pages=1-21 reviews=all discussion=all -->
