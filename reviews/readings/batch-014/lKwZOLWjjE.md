# TurboT2VA — Fast Large-Scale Text-to-Video-Audio Generation via Score-Regularized Consistency Distillation

Coverage | Paper: pp. 1–17, all extracted text including references and appendices. The supplementary audiovisual examples were not inspected | Reviews: 3/3 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · lKwZOLWjjE](https://openreview.net/pdf?id=lKwZOLWjjE) · [Reject](https://openreview.net/forum?id=lKwZOLWjjE&noteId=t1uI4vRXT8)

## What the curriculum changes

TurboT2VA compresses a 40-step, 19B joint video and audio generator into four sampling steps. In [equations 1–9, pp. 3–4](https://openreview.net/pdf?id=lKwZOLWjjE#page=3) both modalities share time and conditioning. Each consistency direction includes the student’s derivative along *both* teacher fields. Normalizing those directions separately limits scale imbalance. Distribution matching uses a separate per-modality teacher-residual normalizer on paired student samples. [§4](https://openreview.net/pdf?id=lKwZOLWjjE#page=5) schedules 2,000 discrete-consistency steps, 500 continuous-consistency steps, then 4,500 steps combining continuous consistency with distribution matching. [Appendix B](https://openreview.net/pdf?id=lKwZOLWjjE#page=14) describes how gradients could interfere. It explicitly leaves actual gradient alignment unmeasured.

[§5 and Tables 3–4](https://openreview.net/pdf?id=lKwZOLWjjE#page=9) then isolate student execution cost at 1024×1792. Linear operators quantize per output channel and activation row, falling back to BF16 on unsupported shapes. Only unmasked self-attention is sparsified. The dense four-step student takes 16.50 s. W8A8 alone takes 14.73 s, sparse attention alone 6.24 s and the full stack 5.83 s. Thus most of the 54.67× generator speedup over the original 318.74 s teacher cannot be assigned to quantization.

## What actually moved a reviewer

[31Vg](https://openreview.net/forum?id=lKwZOLWjjE&noteId=99LcfBnzbe) liked the practical recipe and identified an asymmetry in [Figure 5](https://openreview.net/pdf?id=lKwZOLWjjE#page=9). Comparing the full schedule with direct joint training tests the entire prefix. Changing the last objective after a common prefix tests the suffix. Neither isolates the two early stages. The reviewer requested the two missing paths and diversity for each quality comparison.

[The authors’ expanded comparison](https://openreview.net/forum?id=lKwZOLWjjE&noteId=49VKh7UZiJ) uses eight samples per prompt, though 200 prompts for their student and 50 for other models. The [stage omissions](https://openreview.net/forum?id=lKwZOLWjjE&noteId=KZ9qipDRdB) are more revealing. Starting with continuous consistency alone yielded no usable final checkpoint. Imaging quality fell from 0.6151 at step 800 to 0.1536 at step 1,000. Direct joint training did produce a usable model. Skipping continuous refinement after discrete warm-up lowered Javis from 0.1935 to 0.1687 but increased mean diversity from 0.3318 to 0.3662. These are the response’s results, separate from [Table 2](https://openreview.net/pdf?id=lKwZOLWjjE#page=8). [31Vg then favored acceptance](https://openreview.net/forum?id=lKwZOLWjjE&noteId=HTqtP1J0je), and [the authors promised inclusion](https://openreview.net/forum?id=lKwZOLWjjE&noteId=97C639mPaP).

## What remained open

[3U4x](https://openreview.net/forum?id=lKwZOLWjjE&noteId=vb3BfAOUQm) asked for playable comparisons, failures, uncertainty and total latency because the original audio score fell from 4.902 to 4.486 despite better alignment. [The blinded study](https://openreview.net/forum?id=lKwZOLWjjE&noteId=cZg0fguxfC) reports 145 overall wins against 94 losses, 45 ties and five unjudgeable comparisons with the teacher. Synchronization had 136 ties in 289 comparisons. The reported 65.2% win rate conditions on 135 decisive responses. [New prompt-level intervals](https://openreview.net/forum?id=lKwZOLWjjE&noteId=3KOydMPV1d) come from a different 200 prompts. [Failure examples](https://openreview.net/forum?id=lKwZOLWjjE&noteId=hjyr36gLKb) include motion, camera control and text rendering. [End-to-end tests](https://openreview.net/forum?id=lKwZOLWjjE&noteId=uZfVqyO5p5) give 11.21× and 32.33× including decoding and muxing. The response distinguishes H20 runs from original H20z measurements, though [§6.1](https://openreview.net/pdf?id=lKwZOLWjjE#page=6) labels the original device H20. These measurements cannot simply be subtracted to infer overhead.

[JcVR](https://openreview.net/forum?id=lKwZOLWjjE&noteId=OPKjqCqXjK) questioned novelty beyond rCM and existing acceleration stacks, transition sensitivity and one-backbone evidence. Replies [narrowed the claim to the schedule](https://openreview.net/forum?id=lKwZOLWjjE&noteId=Yh4aVQyL9k), [tested each warm-up](https://openreview.net/forum?id=lKwZOLWjjE&noteId=zN7uatJde1), and [added OVI](https://openreview.net/forum?id=lKwZOLWjjE&noteId=vxNofgU3I7), where staged training improves average diversity while Javis trails DMD alone and the teacher. The [optimized comparison](https://openreview.net/forum?id=lKwZOLWjjE&noteId=dV9u6WF9RA) gives 1.32× over LightX2V at high resolution for the combined system. It still leaves transition sensitivity and the general conditions for choosing each stage open. The [chair](https://openreview.net/forum?id=lKwZOLWjjE&noteId=0A3rK84GLz) credited the additions and remained unconvinced about independent methodological insight.

## Transferable test

For each proposed stage, predict which failure should occur if it is omitted. Keep later objectives and training budget fixed, vary the transition point, and track both intended benefits and costs. A collapsed trajectory, a usable trajectory with changed trade-offs and an unchanged trajectory demand three different explanations.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [3U4x](https://openreview.net/forum?id=lKwZOLWjjE&noteId=vb3BfAOUQm) | 60 | substantive | Traces a conflicting audio metric to a request for blinded playback. No independent listening test is shown. |
| [31Vg](https://openreview.net/forum?id=lKwZOLWjjE&noteId=99LcfBnzbe) | 70 | substantive | Isolates the asymmetric schedule comparison in Figure 5 and updates after the new experiments. |
| [JcVR](https://openreview.net/forum?id=lKwZOLWjjE&noteId=OPKjqCqXjK) | 60 | substantive | Narrows the novelty question to the training transition and requests a sensitivity check. |

<!-- checked pages=1-17 reviews=all discussion=all -->
