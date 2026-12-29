# Real-time Streaming Video Stylization via Rectified Style Flow

Coverage | Paper: pp. 1–19, all extracted text including references, through Appendix C. Video observations are attributed to the reviewer and authors | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Mha5JdZBfU](https://openreview.net/pdf?id=Mha5JdZBfU) · [Reject](https://openreview.net/forum?id=Mha5JdZBfU&noteId=d0nCwDuUd3)

## What the fast configuration actually delivers

The authors want a source-preserving transformation that works on a live stream with limited history. [Eqs. 3–5](https://openreview.net/pdf?id=Mha5JdZBfU#page=4) separate partial corruption of the source from time on a linear path to a paired stylized target. A smaller expected displacement under close correspondence motivates the design. It gives no bound on curvature of the learned flow or student error. [§§4.3–4.7](https://openreview.net/pdf?id=Mha5JdZBfU#page=5) fit a style adapter, freeze the bank during causal training and one-step distillation, then supervise short rollouts on generated histories. A residual adapter can tune a previously trained style on the resulting backbone.

The strongest isolated gains involve history and rollout. [Table 2](https://openreview.net/pdf?id=Mha5JdZBfU#page=9) shows warped perceptual error falling from 0.0581 without generated history to 0.0179 with one latent, and from 0.02776 before rollout fine-tuning to 0.0179 afterward. [Table 9](https://openreview.net/pdf?id=Mha5JdZBfU#page=17) puts the matched history change at 161.70 to 101.94 FPS. The separate 101.73 FPS profile delivers four frames per chunk. Its 4.81 GiB steady memory excludes a [7.52 GiB startup peak](https://openreview.net/pdf?id=Mha5JdZBfU#page=16). A 39.24 ms chunk service time and 78.41 ms inferred median frame latency in the history sweep describe different quantities.

## What the reviewers changed

- [AfCE](https://openreview.net/forum?id=Mha5JdZBfU&noteId=e1lbm7FxEG) credits deployment and style adaptation but asks for a simple partial-noise baseline, a link between bridge geometry and distillation, and the incremental cost versus retraining. [The response](https://openreview.net/forum?id=Mha5JdZBfU&noteId=SU0kXaftKi) reports 185/188 clip-style wins over SDEdit plus LoRA on CLIP-T. DINO source similarity falls from 0.9723 to 0.7653. Those wins concern style strength. The response establishes neither trajectory straightness nor equal-budget one-step superiority. Given existing style adapters, ten teacher trajectories per style and 100 updates lift mean CLIP-T from 0.2361 to 0.2464, versus 0.2523 for retrained H1. The latter uses 1,800 trajectories and incurs worse temporal and content metrics. Initial adapter costs and elapsed recovery time remain separate.
- [1k4F](https://openreview.net/forum?id=Mha5JdZBfU&noteId=ylMxnyFR0R) checks the supplementary videos for texture fluctuation, a missing vehicle, changed facial expression and distorted hanging bells. The reviewer contrasts those failures with global embedding metrics on only 81 frames and catches the native VAE versus optimized codec ambiguity between [Appendix A](https://openreview.net/pdf?id=Mha5JdZBfU#page=13) and [Table 8](https://openreview.net/pdf?id=Mha5JdZBfU#page=17). [The authors](https://openreview.net/forum?id=Mha5JdZBfU&noteId=p0yjpiwWj2) acknowledge the examples and say main quality used TAE and mixed FP8. Their 0.0185 after rollout differs from the submitted 0.0179. No crossed codec-by-precision test separates effects. An added frozen-versus-joint adapter experiment improves style when frozen and content when jointly trained, limiting the claim of disentanglement.
- [kKXM](https://openreview.net/forum?id=Mha5JdZBfU&noteId=Yy9ApLjGSL) challenges novelty over simply rescaling SDEdit time, teacher errors and one corruption setting for all styles. [The reply](https://openreview.net/forum?id=Mha5JdZBfU&noteId=Bp8hT7TQBk) identifies the extra paired source–target displacement term, which vanishes for reconstruction. That makes [Table 4's reconstruction sweep](https://openreview.net/pdf?id=Mha5JdZBfU#page=15) particularly weak evidence for stylization. New teacher-level style optima vary across 0.2, 0.3 and 0.6. The authors concede teacher errors can persist. [The reviewer retains 2](https://openreview.net/forum?id=Mha5JdZBfU&noteId=l1xBdwKvEf) after accepting the formulation was explained.

The [chair](https://openreview.net/forum?id=Mha5JdZBfU&noteId=I08U2CVvWJ) asks for direct stylization validation and long-stream testing. The discussion does supply a style sweep, but it leaves the final deployed student comparison undercontrolled. The [AI statement](https://openreview.net/pdf?id=Mha5JdZBfU#page=10) covers methodology discussions, code, data processing, interpretation, literature and writing.

## Transfer to PTQ

Measure quality and runtime on the same serialized artifact. Cross codec and precision at fixed history, then perform a second comparison at matched perceptual strength. Include a copy-input baseline for correspondence metrics. Track local object survival and drift well beyond the training horizon. [Figure 7](https://openreview.net/pdf?id=Mha5JdZBfU#page=8) illustrates why rankings matter separately. Against JoyAI the model gets 55.6% on content and 51.9% on temporal behavior but only 38.9% overall.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer AfCE](https://openreview.net/forum?id=Mha5JdZBfU&noteId=e1lbm7FxEG) | 60 | substantive | Requests a specific simpler pipeline and the recovery cost conditional on a trained adapter. Does not establish which bridge should be straighter. |
| [Reviewer 1k4F](https://openreview.net/forum?id=Mha5JdZBfU&noteId=ylMxnyFR0R) | 80 | substantive | Identifies specific failures in three video artifacts and cross-checks codec descriptions. Authors confirm examples, though their frequency remains unknown. |
| [Reviewer kKXM](https://openreview.net/forum?id=Mha5JdZBfU&noteId=Yy9ApLjGSL) | 60 | mixed | Returns to distinguish a clarified objective from a novelty case and follows teacher error through the reply. Initial equivalence to rescaled SDEdit overlooks paired supervision. |

<!-- checked pages=1-19 reviews=all discussion=all -->
