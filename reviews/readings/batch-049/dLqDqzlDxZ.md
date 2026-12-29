# On the Quantization of Neural Video Codecs

Coverage | Paper: pp. 1–29 of 29 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 9 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=dLqDqzlDxZ#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=dLqDqzlDxZ) · [Chair](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=PiLjQDpyPI) · [Reject](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=xdZEvDiV1K)

## Where is a bit worth most in a recurrent system?

The authors study how much extra bitrate neural codecs need to retain quality after quantization. They cross two coding designs with three ways of carrying information between frames, using related components to limit architectural variation (§§3–4). They quantize one decoder component at a time. For the main decoder in masked conditional residual coding with hybrid memory, W8A16 raises BD-rate by 1.8% after post-training quantization and .6% after quantization-aware training. W16A10 costs 10.1% and 5.6% respectively (Table 3). In this configuration, training recovers more of the weight loss proportionally. Channelwise weights and tensorwise activations receive different quantization granularity (§4.1).

## The strongest competing explanations

[ELjB](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=3QcEyRBnxb) asks if the sensitive component simply has more parameters. [The authors' check](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=19acGwxxwm) weakens that account. At W8A10 the 18.1 MB hyperprior costs just 1.5% in MCR-Hybrid, against 12.8% for the 14.8 MB main decoder. Size alone misses the ordering. The same response distinguishes use of the released DCVC-FM checkpoint from training other variants. [The hardware response](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=g5cdABnPG1) concedes that floating-point simulation establishes neither integer interoperability nor wall-clock gains.

[U8x3](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=2qyQwxsWCD) presses for a clear distinction between prior architectures, a proposed method and a diagnostic study, along with motion examples and distribution analysis. [The authors credit HyTIP](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=eAhpisfZ0W) and present mixed precision as an application of the analysis. Their [histogram discussion](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=z5KOWXETvv) supplies a second warning. A high-variance hyperprior activation can have poor local signal-to-noise ratio despite small downstream loss. The probe selects particular tensors, so this cannot rule out all distributional predictors.

[5r36](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=rQsKPtHPl1) asks about long-term drift, transfer, automated allocation and [device costs](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=qzKzYuIb4V). The [long-sequence test](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=OvjXp25UDJ) changes both sequence length and refresh interval. Against DCVC-FM FP32, mixed precision with training averages −3.05% on two datasets but reaches +.9% on UVG. The [allocation](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=DgDuXfCa46) remains manual. Most importantly, the [MaskCRT reply](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=uWOFFJT1oh) claims the main decoder remains most sensitive. Its own table lists rate penalties of **40.0% hyperprior, 34.5% motion, 15.3% main and 2.7% prediction**. Verify the column labels before either accepting the [transfer claim](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=ZuESc5zO6h) or declaring a reversal.

## When does a characterization change practice?

The [chair](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=PiLjQDpyPI) sees insufficient evidence that the findings change design decisions. One prospective test would freeze the ordering learned on the original backbone, allocate a fixed bit-operation budget on a held-out codec and compare against size-based and uniform choices. Table 7 gives a useful starting point at 0.12 G bit operations per pixel for both W8A16 and mixed precision. Table 6's 192 to 84 weighted memory change implies a 56.25% reduction, despite the printed 51%.

The chair separately reports a program-chair citation hallucination flag without identifying the reference. Section 6.19 discloses author use of ChatGPT for grammar and polishing. Neither item establishes the origin of the citation issue or any reviewer tool use.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [U8x3](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=2qyQwxsWCD) | 70 | substantive | Separates two meanings of neural video coding and asks which pieces are inherited. The requested histograms alone cannot explain performance. |
| [ELjB](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=3QcEyRBnxb) | 70 | substantive | Proposes the parameter-count alternative and checks what low-bit deployment and shortened training mean. The response addresses size more directly than computational depth. |
| [5r36](https://openreview.net/forum?id=dLqDqzlDxZ&noteId=rQsKPtHPl1) | 60 | substantive | Asks for a long-horizon test and a backbone transfer check that reveal important limits. No follow-up reconciles the new table with the stated conclusion. |

<!-- checked pages=1-29 reviews=all discussion=all -->
