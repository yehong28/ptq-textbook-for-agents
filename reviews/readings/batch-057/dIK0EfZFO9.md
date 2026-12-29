# Low-Rank Quantization-Aware Training for LLMs

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 13 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=dIK0EfZFO9#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=dIK0EfZFO9) · [Chair](https://openreview.net/forum?id=dIK0EfZFO9&noteId=LQJcBKhNee) · [Reject](https://openreview.net/forum?id=dIK0EfZFO9&noteId=Umny8JmSc4)

## Train the object that will be exported

LR-QAT places a trainable low-rank product inside rounding and clipping (Eqs. 4–8, pp. 5–6). The pretrained weights normalized by their initial scale stay frozen. The external scale can still move. Materializing the integer result removes any separate adapter at inference. Rank one can flip many independently located rounding decisions because different weights sit at different distances from a threshold. The suggestion in §5.1 that a low-rank product can induce a high-rank difference is plausible. Whether that explains the nearly flat rank curve needs direct measurement.

Table 2 shows the value of storing information discarded at export. At three bits, discarding the frozen fractional part with default initialization adds 20.5 WikiText-2 perplexity over the FP32 reference. Retaining five fractional bits adds 0.01. One LoftQ initialization step recovers much of the loss even without those bits. This suggests testing how much information about *distance to a boundary* must survive during optimization.

## An apparent speed advantage has two sources

[Qdxf](https://openreview.net/forum?id=dIK0EfZFO9&noteId=yZ1ZHc5ySG) sees limited novelty and asks to extend the resource comparison. The [response](https://openreview.net/forum?id=dIK0EfZFO9&noteId=27qGTEtqMq) points to [new results](https://openreview.net/forum?id=dIK0EfZFO9&noteId=aIFGA8CweZ) in Table F2. On LLaMA-2 7B, LR-QAT takes 20.5 GB against 62.2 GB for checkpointed LSQ, 19.9 for PEQA and 11.6 for OmniQuant. The headline 98.5 GB baseline lacks checkpointing. At three bits LR-QAT gets 6.22 perplexity in 4.23 hours, then 6.13 in 42.3 hours, versus 6.58 in 1.21 hours for OmniQuant.

At equal effective batch, Table F1 (p. 24) shows 3248 versus 2938 seconds per 100 steps at microbatch one. The drop to 1522 uses four sequences per device step, enabled by the memory savings. The substantial throughput gain is conditional on using the spare memory. Table E1 separately simulates the cost of an unfused adapter with INT8 weights and BF16 multiplication.

## What would change the interpretation?

[bMgZ](https://openreview.net/forum?id=dIK0EfZFO9&noteId=ycXKqcPpoK) challenges initialization, missing measurements, scale restrictions, recomputation and token budget. The [authors](https://openreview.net/forum?id=dIK0EfZFO9&noteId=5KoU9dLaFt) provide [baseline results](https://openreview.net/forum?id=dIK0EfZFO9&noteId=vMZBWgjTbW) and a [range study](https://openreview.net/forum?id=dIK0EfZFO9&noteId=jRcCiTx4oq). Three-bit per-channel LR-QAT ends at 7.99 with min-max versus 6.13 after selecting the range. Even prolonged training remembers initialization. The [exchange](https://openreview.net/forum?id=dIK0EfZFO9&noteId=vzAuJ6Ghim) [distinguishes](https://openreview.net/forum?id=dIK0EfZFO9&noteId=vpckDevEv7) tuning the frozen representation before training from learning its output scale. [Approximate backward computation](https://openreview.net/forum?id=dIK0EfZFO9&noteId=EwsuaBrBlZ) and rank versus tokens remain open.

[NFjd](https://openreview.net/forum?id=dIK0EfZFO9&noteId=UytOwPobwE) [traces baseline data](https://openreview.net/forum?id=dIK0EfZFO9&noteId=y2GZpnmM2F) after the [first reply](https://openreview.net/forum?id=dIK0EfZFO9&noteId=VM4V4WJzeO). The [authors concede](https://openreview.net/forum?id=dIK0EfZFO9&noteId=naO7UdTjFo) that extended pretraining describes the use case. [Changing OmniQuant calibration](https://openreview.net/forum?id=dIK0EfZFO9&noteId=yb807tI8Hx) to SlimPajama *worsens* all 18 reported WikiText perplexities, including 37.37 to 73.49 at two bits on LLaMA-2 7B per channel. This strengthens the comparison on that metric while leaving unequal budgets.

[ipQw](https://openreview.net/forum?id=dIK0EfZFO9&noteId=rS2e0tyKtg) [raises 6 to 8](https://openreview.net/forum?id=dIK0EfZFO9&noteId=QkUeKHKrS3) after [clarifications](https://openreview.net/forum?id=dIK0EfZFO9&noteId=MEooUhcTO9) on memory and closest work. The categorical claim that QA-LoRA cannot use large groups deserves correction given the [separate group-128 comparison, Table 8](https://openreview.net/pdf?id=aJnKjvTtPq#page=10). Direct QA-LoRA experiments remain [promised](https://openreview.net/forum?id=dIK0EfZFO9&noteId=u8EN7uhTCz). The [chair](https://openreview.net/forum?id=dIK0EfZFO9&noteId=LQJcBKhNee) cites novelty and coverage.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Qdxf](https://openreview.net/forum?id=dIK0EfZFO9&noteId=yZ1ZHc5ySG) | 50 | mixed | Prompts an informative resource comparison but repeats LSQ as both covered and missing. |
| [bMgZ](https://openreview.net/forum?id=dIK0EfZFO9&noteId=ycXKqcPpoK) | 70 | substantive | Clarifies the arbitrary storage scale, approximate backward pass and token count in dialogue. The proposed saving comes with unmeasured gradient error. |
| [NFjd](https://openreview.net/forum?id=dIK0EfZFO9&noteId=UytOwPobwE) | 70 | substantive | Cross-checks the provenance of OmniQuant results and induces a dataset intervention. Its direction favors LR-QAT and some baseline numbers were newly generated. |
| [ipQw](https://openreview.net/forum?id=dIK0EfZFO9&noteId=rS2e0tyKtg) | 60 | substantive | Spots the missing PEQA category and ambiguous closest comparator and explicitly updates. Accepts a categorical claim on group size that merits checking. |

<!-- checked pages=1-24 reviews=all discussion=all -->
