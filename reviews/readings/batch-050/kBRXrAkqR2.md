# SplitQuant — Efficient Low-Bit Quantization for Diffusion Transformers via In-Channel Dimension Splitting

Coverage | Paper: pp. 1–20, all extracted text including references, with post-submission results and qualitative captions, without visual scoring | Reviews: 4/4 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · kBRXrAkqR2](https://openreview.net/pdf?id=kBRXrAkqR2) · [Reject](https://openreview.net/forum?id=kBRXrAkqR2&noteId=ngIqNPviAU)

## Which part of the pipeline got cheaper?

A gate depending on the diffusion timestep can obstruct folding a rotation into adjacent layers [Eq. 1, p. 2](https://openreview.net/pdf?id=kBRXrAkqR2#page=2). The authors want a cheaper transform at inference. They split the reduction dimension and use paired Kronecker transforms and inverses within each slice [Eqs. 4–5, p. 5](https://openreview.net/pdf?id=kBRXrAkqR2#page=5). For balanced factors, four slices halve the arithmetic **of the transform** [Appendix A.2, pp. 14–15](https://openreview.net/pdf?id=kBRXrAkqR2#page=14). The dense product retains its dimensions. Eq. 7 weights squared reconstruction errors by squared gate size, so some errors shrink and others grow. The authors also separate calibration gradients by branch [§3.3, pp. 6–7](https://openreview.net/pdf?id=kBRXrAkqR2#page=6).

Two comparisons matter. On PixArt-Σ, MJHQ FID rises from 16.1 in FP16 to 20.5 with SplitQuant GPTQ and 19.6 with SVDQuant, while reward favors SplitQuant [Table 1, p. 8](https://openreview.net/pdf?id=kBRXrAkqR2#page=8). On sDCI the gap to full precision is smaller. GPTQ with 8 slices has better FID than 2, but with 16 slices LPIPS worsens [Table 6, p. 16](https://openreview.net/pdf?id=kBRXrAkqR2#page=16). A single optimal count would require timings along that curve.

## What the reports changed

- [LXf6](https://openreview.net/forum?id=kBRXrAkqR2&noteId=JowotdzSnH) derives the output shape, considers memory traffic, asks how error approaches channel scaling in the many-slice limit, and separates a faster subroutine from user savings. Their intensity expression itself flips the square-root factor. The [reply](https://openreview.net/forum?id=kBRXrAkqR2&noteId=yq0cAA8AEp) correctly concatenates operands before multiplication, defines losses on the two branch outputs and lists three model-specific learning rates. The latter provides little evidence of a layer-adaptive rule. [Kernel benchmarks](https://openreview.net/forum?id=kBRXrAkqR2&noteId=1aBFtck6GI) show 2.57× BF16 versus 2.24× for FlatQuant on one shape. The [slice sweep and latency report](https://openreview.net/forum?id=kBRXrAkqR2&noteId=bpeU2xHfpn) give a much smaller 5.7% latency reduction against FlatQuant.
- [o1WF](https://openreview.net/forum?id=kBRXrAkqR2&noteId=s27Lk7dASy) asks for actual latency, video, parameter overhead and the meaning of the figure's dots. [The time breakdown](https://openreview.net/forum?id=kBRXrAkqR2&noteId=Or88Z4SuSV) lists linear projections summing to 198.49 ms of 198.50 ms claimed end to end. That leaves essentially nothing for attention, conditioning or decoding. Ask what the timer encloses. [The second reply](https://openreview.net/forum?id=kBRXrAkqR2&noteId=GAK207xG5Y) adds video and clarifies the ellipsis, but its arithmetic is wrong. Four times (64² + 96²) equals 53,248, exactly the unsplit count, twice the claimed 26,624. Weight tying could change this. Indexed independent factors in the method and Appendix A.4 conflict with sharing language in the conclusion.
- [U8dJ](https://openreview.net/forum?id=kBRXrAkqR2&noteId=qipFAaijUu) questions breadth, baseline choice, calibration size, hardware, quality and fonts. [Extra controls](https://openreview.net/forum?id=kBRXrAkqR2&noteId=2uJNuD1r4z) include language models and a claimed 64–512 sample sweep. [L20 timings](https://openreview.net/forum?id=kBRXrAkqR2&noteId=h7FwBuZVDV) give 205.21 ms for SVDQuant versus 198.50 ms here. [Thresholds, W2A2 and rendering fixes](https://openreview.net/forum?id=kBRXrAkqR2&noteId=NpfAPqcyu4) narrow the story. W2A2 FID of 360.60 is still catastrophic. The cited Wan score of 69.29 belongs to RTN, while GPTQ earns 68.59 against BF16 at 70.11 on eight selected dimensions [Table 2, p. 9](https://openreview.net/pdf?id=kBRXrAkqR2#page=9).
- [9mzz](https://openreview.net/forum?id=kBRXrAkqR2&noteId=GVGQWeEOdz) describes GPT and LLaMA experiments absent from this study. The surviving questions concern sensitivity and uniform boundaries. [The authors](https://openreview.net/forum?id=kBRXrAkqR2&noteId=uSkOYtJZBJ) justify uniform tiling. Their [error bound](https://openreview.net/forum?id=kBRXrAkqR2&noteId=8SAF6I9pkh) fails for two identical scalar slice residuals of one. Squaring the sum gives four, summing squares gives two. A generic upper bound needs a factor equal to the slice count or an assumption on cross terms.

The [chair](https://openreview.net/forum?id=kBRXrAkqR2&noteId=ABJkTEDJgy) treats the extent of missing submission evidence as decisive. The authors explicitly date the Wan experiment to after submission. The archived manuscript contains it. [Appendix A.1](https://openreview.net/pdf?id=kBRXrAkqR2#page=14) discloses manuscript language assistance only. No review authorship follows from that.

## Transfer

Ask for incremental savings over the closest working system, then sum the component timings yourself. A convincing speed ratio can coexist with an incomplete boundary. A wrong-paper review can be dropped here without losing that lesson.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer U8dJ](https://openreview.net/forum?id=kBRXrAkqR2&noteId=qipFAaijUu) | 60 | substantive | Names absent controls and a viewer-specific issue. The low-bit title alone hardly demands W2A2. |
| [Reviewer 9mzz](https://openreview.net/forum?id=kBRXrAkqR2&noteId=GVGQWeEOdz) | 30 | misplaced | Describes a different model family, experiments and method. Misrouting or a human mix-up could also explain that mismatch. |
| [Reviewer o1WF](https://openreview.net/forum?id=kBRXrAkqR2&noteId=s27Lk7dASy) | 50 | mixed | Asks for a useful overhead breakdown and explains the missing video evidence. Offers little independent analysis of the kernel. |
| [Reviewer LXf6](https://openreview.net/forum?id=kBRXrAkqR2&noteId=JowotdzSnH) | 80 | substantive | Checks tensor dimensions, a limiting case, code availability and time share independently. The arithmetic intensity simplification has an error. |

<!-- checked pages=1-20 reviews=all discussion=all -->
