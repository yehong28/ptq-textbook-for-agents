# Mask-On — Compact Activation-Calibrated Merging for Autoregressive and Diffusion Language Models

Coverage | Paper: pp. 1–28, all extracted text including references, through Appendix E. Some layout and glyphs in Figure 1 are garbled. Later revision sections cited by authors are unavailable | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · db6NrHuZbK](https://openreview.net/pdf?id=db6NrHuZbK) · [Reject](https://openreview.net/forum?id=db6NrHuZbK&noteId=O0Kz0MpZC1)

## The unit of comparison is a pair of usable modes

[Sections 3.1–3.3](https://openreview.net/pdf?id=db6NrHuZbK#page=4) start with aligned autoregressive (AR) and diffusion checkpoints. Keep AR intact, pack the signs and support of large positive and negative weight differences and store the diffusion embedding and head in full. Replay 128 completed diffusion generations to fit one nonnegative scale per output channel. [Equations 6–8](https://openreview.net/pdf?id=db6NrHuZbK#page=5) solve least squares on recorded projection outputs, then pick one global pruning level from 19 candidates. [Proposition 1](https://openreview.net/pdf?id=db6NrHuZbK#page=16) proves empirical optimality within that restricted family. [Appendix C.3](https://openreview.net/pdf?id=db6NrHuZbK#page=20) passes activations through every expert regardless of routing. The [AI disclosure](https://openreview.net/pdf?id=db6NrHuZbK#page=10) covers drafting, search, figures, implementation and debugging.

[Table 2](https://openreview.net/pdf?id=db6NrHuZbK#page=7) reuses unchanged AR scores. Three dense diffusion reconstructions match or exceed the original mean, yet LLaDA2.0-mini falls from 82.24 to 68.18, including a [25.2-point MBPP loss](https://openreview.net/pdf?id=db6NrHuZbK#page=6). [Table 4](https://openreview.net/pdf?id=db6NrHuZbK#page=8) gives 72.89 with channel RMS and 73.97 with output fitting, or +4.05 versus a *weaker* channel weight-fit control. [Table 10](https://openreview.net/pdf?id=db6NrHuZbK#page=24) shows the RMS contrast turns positive on SDAR alone. [Table 9](https://openreview.net/pdf?id=db6NrHuZbK#page=23) gives a useful counterexample to intuition about matching denoising states. On WeDLM calibration at masked positions alone yields 2.94 versus 80.09 for replay.

## Tests from the reviewers

* [xSkZ](https://openreview.net/forum?id=db6NrHuZbK&noteId=UghunhrihI) accepted the breadth and asked which failure of T-Switch actually required each modification for AR-to-diffusion transfer. [Table 11](https://openreview.net/pdf?id=db6NrHuZbK#page=25) shows longer sign and support streams explain much of the extra cost. The [authors’ final remarks](https://openreview.net/forum?id=db6NrHuZbK&noteId=vgHBe1vU1i) concede modest gains over a suitably tuned baseline and report a large penalty at its default setting on SDAR. This supports a selection rule under limited tuning. A rate-matched frontier and equivalent selection budget are still necessary.
* [wUDX](https://openreview.net/forum?id=db6NrHuZbK&noteId=IRYS8HUDRk) put the 14.06-point loss against the resource actually saved. [Appendix E](https://openreview.net/pdf?id=db6NrHuZbK#page=28) explicitly materializes two dense states in draft-and-review. [Figure 2 and Table 6](https://openreview.net/pdf?id=db6NrHuZbK#page=9) sum generation times excluding switches. The [later report](https://openreview.net/forum?id=db6NrHuZbK&noteId=vgHBe1vU1i) describes one resident backbone and batch 32 versus 8 at 32 GiB. The reported improvement matters if quality and service time remain acceptable. Its protocol cannot be checked here.
* [UywZ](https://openreview.net/forum?id=db6NrHuZbK&noteId=57FdtoJBvI) suggested storing two INT8 models instead, composing with an INT8 anchor, reviewing without switching, sharing caches, and probing mask structure. Also asked to distinguish T-Switch earlier in the paper. The proposed zero overhead estimate neglects the second full-precision vocabulary tensors. Fast dLLM v2 alone requires about 2.18 GB for them. The [authors report](https://openreview.net/forum?id=db6NrHuZbK&noteId=vgHBe1vU1i) stronger diffusion retention with a quantized anchor plus update than two INT8 endpoints, roughly 22 ms to restore AR, worse review without a switch, failed cache reuse and **random positions within about one point with refitted scales**. The randomization protocol matters. Preserving true signs at random positions would still transmit task information.

## Verdict and transfer

The only archived response is the final remarks. The original supplement ends at E. Later §5.3 and Appendices F–I, along with specific exchanges and possible score movement described by authors, are unavailable. [The chair](https://openreview.net/forum?id=db6NrHuZbK&noteId=nCZIHngVI5) says all ratings remained negative and questioned when two modes justify the overhead.

For PTQ, compare the best cheaper way to serve the same requests. Report successful answers per second at fixed memory including switches. [Table 12](https://openreview.net/pdf?id=db6NrHuZbK#page=26) gives a useful numerator check at threshold 0.8, with AR review rescuing 56 drafts and breaking 13. Its 86.73% remains below standalone AR’s 90.83%. Then randomize support and refit scales at identical bytes to see how much signal survives.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer xSkZ](https://openreview.net/forum?id=db6NrHuZbK&noteId=UghunhrihI) | 60 | substantive | Pairs a storage mismatch with a demand for task-specific failure analysis. Provides no direct intervention for separating those effects. |
| [Reviewer wUDX](https://openreview.net/forum?id=db6NrHuZbK&noteId=IRYS8HUDRk) | 60 | substantive | Connects the actual dense inference implementation to the endpoint loss, while leaving the value of storage alone unpriced. |
| [Reviewer UywZ](https://openreview.net/forum?id=db6NrHuZbK&noteId=57FdtoJBvI) | 70 | substantive | Investigates an existing quantized checkpoint and develops alternative serving tests, qualifying the assumptions. The storage estimate overlooks duplicated vocabulary tensors. |

<!-- checked pages=1-28 reviews=all discussion=all -->
