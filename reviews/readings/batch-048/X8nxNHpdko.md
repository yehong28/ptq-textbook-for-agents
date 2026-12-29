# CLoSeR | Does a stable distribution mean the same image came back?

[Submission](https://openreview.net/pdf?id=X8nxNHpdko#page=1) · [Rejected](https://openreview.net/forum?id=X8nxNHpdko&noteId=1LMxwaNyjR) · 23 extracted pages including the illustrated appendix, four reviews and nine other notes. The image panels are represented only by labels and captions. No claim of independently judging visual quality.

## A realistic goal for the extra module

A frozen stylizer produces the initial image. A separate VQ-GAN trained on target images reconstructs it. [Sections 3.2–3.3](https://openreview.net/pdf?id=X8nxNHpdko#page=4) add rank-eight adapters, 1,024 entries per new style and fixed spatial encodings before quantization. [Appendix A](https://openreview.net/pdf?id=X8nxNHpdko#page=15) routes by a supplied style identifier. The reusable component is a style-specific corrector for several generators. It still requires style training. Frozen old modules can offer retention through isolation. Positive transfer needs a comparison with separate adapters trained from the same starting checkpoint and evaluation on old and new styles. In [Table 12](https://openreview.net/pdf?id=X8nxNHpdko#page=19), AesPA-Net's Monet FID rises from 12.02 to 12.48 after adding a style while CAST improves.

## An experiment worth preserving even when it finds little

[a6PH](https://openreview.net/forum?id=X8nxNHpdko&noteId=w5ngOFXeZd) asks what the continual part buys, whether discretization reduces diversity and whether to run the refiner twice. [The authors](https://openreview.net/forum?id=X8nxNHpdko&noteId=g0SjyYycJi) invoke KID and modular reuse. An aggregate distance cannot by itself establish whether two different inputs keep their individual features. [The two-pass results](https://openreview.net/forum?id=X8nxNHpdko&noteId=9UdQcc8bc2) in [Table 13](https://openreview.net/pdf?id=X8nxNHpdko#page=20) are more interesting. StyleID FID stays at 22.36, AdaAttN stays at 24.60 and DiffuseIT moves 26.46→26.60. DiffuseIT ArtFID moves 39.38→39.59, exceeding the stated 0.1 bound. Vanilla VQ-GAN alone beats the full AdaAttN refiner on all three measures.

**Our test.** Permute the second-pass outputs among the original inputs. The multiset stays identical, so FID stays fixed even if every identity changes. To test whether the operator is nearly idempotent, compare corresponding outputs after one and two passes, then inspect changes in code assignments. To test whether it is useful, measure the first-pass correction against the desired change. A perfect identity passes the first test and fails the second.

## What the remaining reviewers changed

- [CDjB](https://openreview.net/forum?id=X8nxNHpdko&noteId=Qpv30kQVMR) asks how far LoRA alone gets. The [reply](https://openreview.net/forum?id=X8nxNHpdko&noteId=3TAOyXWdE6) gives six-backbone MetFace FID of 28.33 initially, 26.85 with VQ-GAN, 25.38 with LoRA and 24.98 with the bundle. The last 0.40 cannot establish the necessity of each of two further changes. [Table 5](https://openreview.net/pdf?id=X8nxNHpdko#page=10) shows mean landmark error .0340→.0330 with spatial encoding, but StyleID .0338→.0341. [The cost clarification](https://openreview.net/forum?id=X8nxNHpdko&noteId=UoTqTZDy7H) resolves the reviewer's confusion about which generator is trained. The extra 55 ms nearly doubles the [56 ms CAST path](https://openreview.net/pdf?id=X8nxNHpdko#page=8) and adds under 1% to the 5.848 s StyleID path. The same absolute overhead can change a recommendation.
- [pW9j](https://openreview.net/forum?id=X8nxNHpdko&noteId=7HAjY9Cl1G) separates codebook capacity, training coverage and degraded inputs. [The answer](https://openreview.net/forum?id=X8nxNHpdko&noteId=b18WamVRNX) largely resolves size. MetFace FID at 256 versus 1,024 entries is 24.18 versus 24.13. This does not test poor training coverage. Degraded CAST KID worsens by 9% even as FID improves.
- [pDDG](https://openreview.net/forum?id=X8nxNHpdko&noteId=nDIsHiYhL3) questions the visual gaps, resolution and missing comparators. [The authors add StyleSSP and a preference study](https://openreview.net/forum?id=X8nxNHpdko&noteId=bNWUkKeJ8U), and [rerun at 512 pixels](https://openreview.net/forum?id=X8nxNHpdko&noteId=s0eUbhtqqK). The four datasets' unweighted preference average for the full system is 75.8%. This compares three whole pipelines. A blinded comparison of LoRA alone with the full method is still missing. Reconcile the participant counts on [p. 8](https://openreview.net/pdf?id=X8nxNHpdko#page=8) with the [statement on p. 11](https://openreview.net/pdf?id=X8nxNHpdko#page=11) that no human subjects were involved. At higher resolution, AdaAttN KID moves .0696→.0728 in the unfavorable direction.

The [chair](https://openreview.net/forum?id=X8nxNHpdko&noteId=tdebE3KLI0) credits quantitative gains, judges component evidence incomplete and asks why a good reconstructor should fix bad inputs. No reviewer follow-up is archived. A precise answer would stratify examples by initial distortion and measure both improvement on bad cases and harm to good ones on the same scale.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [pW9j](https://openreview.net/forum?id=X8nxNHpdko&noteId=7HAjY9Cl1G) | 60 | substantive | Separates anchor capacity from coverage and asks for controlled degradations. Several generator types were already included. |
| [CDjB](https://openreview.net/forum?id=X8nxNHpdko&noteId=Qpv30kQVMR) | 60 | mixed | Requests a discriminating LoRA-only control but conflates the refiner with the frozen base generator. |
| [pDDG](https://openreview.net/forum?id=X8nxNHpdko&noteId=nDIsHiYhL3) | 60 | substantive | Connects visually subtle differences to a preference study and a resolution change. The figure judgment cannot be checked here. |
| [a6PH](https://openreview.net/forum?id=X8nxNHpdko&noteId=w5ngOFXeZd) | 70 | substantive | Proposes passing the output through the same map again and distinguishes independent style fitting from continual learning. No subsequent interpretation of the experiment. |

<!-- checked pages=1-23 reviews=all discussion=all -->
