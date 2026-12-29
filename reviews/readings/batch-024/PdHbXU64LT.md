# ReQuant — Fixed-Grid Discrete Refinement for Post-Training Quantization

Coverage | Paper: pp. 1–28 of 28 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: no archived chair report and no archived decision

[Manuscript](https://openreview.net/pdf?id=PdHbXU64LT#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=PdHbXU64LT) · Chair · Decision unavailable

## Which quadratic did the experiment minimize?

ReQuant asks how much accuracy is recoverable by changing only the integer codes in a quantized checkpoint. Scales, zero points, bit widths and the inference format stay fixed. Fitting still requires the original weights and calibration activations from both paths. Pages 3–5 and 14–16 show how to cache the input Gram matrix and an activation mismatch term, score each proposed code change by its exact quadratic loss difference and update the gradient incrementally. With fixed statistics, strict descent on a finite grid bounds the number of accepted moves. A certificate of local optimality requires exhausting the neighborhood. The usual four sweeps need not do so.

[hJLA](https://openreview.net/forum?id=PdHbXU64LT&noteId=6id3EJlnAM) predicts less headroom when the initializer already accounts for activation mismatch. On Llama-3 8B W3A4, RTN jumps from 36.41 to 58.26 while GPTAQ moves from 58.65 to 58.71 (Table 18, p. 27). Table 7, p. 19 confirms the cost even for GPTAQ on Qwen3-14B, from 35.3 to 128.6 minutes. Initial quality also differs. To isolate mismatch, hold the starting codes fixed and vary its correction. The reviewer’s format question has two distinct answers. Nonuniform scalar levels permit enumeration using their actual differences. An additive vector code can move several coordinates together, breaking the single-coordinate calculation.

[ARFx](https://openreview.net/forum?id=PdHbXU64LT&noteId=Zr7a3XudAF) identifies CDQuant plus GPTAQ as a close conceptual competitor and asks about improved GPTQ variants and block objectives. Table 2, p. 9 compares against FlexRound. Starting from its codes would still leave a gap between the linear layer loss and the nonlinear block objective. Measure both after each pass.

[LJU2](https://openreview.net/forum?id=PdHbXU64LT&noteId=gYb7BcuLgo) calls for direct comparisons with QuantEase, QuIP and CDQuant and reports a default mismatch coefficient of 0.3 in released code. Algorithm 1 has implicit unit weight. The implementation and run settings remain unverified. Consistently rescaling the linear term would preserve descent for a modified quadratic, while a move could increase the published objective. Log both losses for the same accepted moves and rerun with coefficients zero, 0.3 and one. Pair calibration samples and timings. Table 19, p. 28 explicitly combines different run records, and Tables 9–10 already show lower perplexity alongside worse GPTQ accuracy without rotation.

Page 10 discloses author AI assistance with English, table checks, comparative interpretation and LaTeX. The register lists withdrawal. No archived reply or chair report resolves the code question or explains the disposition.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [hJLA](https://openreview.net/forum?id=PdHbXU64LT&noteId=6id3EJlnAM) | 70 | substantive | Connects diminishing returns to a shared objective and checks the runtime ratio. Initial quality confounds the mechanism. |
| [ARFx](https://openreview.net/forum?id=PdHbXU64LT&noteId=Zr7a3XudAF) | 60 | substantive | Separates coordinate search from mismatch correction and identifies the nonlinear block boundary. Offers no direct equivalence test. |
| [LJU2](https://openreview.net/forum?id=PdHbXU64LT&noteId=gYb7BcuLgo) | 80 | substantive | Reports an independent script check with a specific default and asks which descent guarantee survives. The setting used for the tables is unknown. |

<!-- checked pages=1-28 reviews=all discussion=all -->
