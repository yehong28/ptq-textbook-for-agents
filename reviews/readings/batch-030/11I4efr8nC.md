# Elastic Prediction from the First Time-Step — Spiking Neural Networks with Temporal Membrane Biasing

Coverage | Paper: pp. 1–18, all extracted text including references | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 11I4efr8nC](https://openreview.net/pdf?id=11I4efr8nC) · [Reject](https://openreview.net/forum?id=11I4efr8nC&noteId=PJiWgreUqS)

## Which time steps can influence the target?

The authors want early predictions that can be refined by continuing the same spiking network, retaining its converged output. [Figures 5–6, pp. 4–5](https://openreview.net/pdf?id=11I4efr8nC#page=4) show low cosine alignment with accumulated outputs early in deep networks and a shift with membrane offset. [Figure 7 and Eq. 8, p. 6](https://openreview.net/pdf?id=11I4efr8nC#page=6) introduce learned channel and time offsets with compensating charge so their sum vanishes. After quantization-aware training and conversion, the backbone stays frozen and the biases are trained. [Tables A2–A4, PDF pp. 16–17](https://openreview.net/pdf?id=11I4efr8nC#page=16) specify one extra ImageNet epoch after 20–100 QAT epochs depending on model.

[Table 1, p. 7](https://openreview.net/pdf?id=11I4efr8nC#page=7) gives ViT-L 70.25% first-step accuracy against 0.10% with DCGS, a 70.15 **percentage point** gap across different recipes. A better indicator of practical value is [Fig. 8 and §5.3, p. 8](https://openreview.net/pdf?id=11I4efr8nC#page=8). With different confidence thresholds the authors report 24.3% fewer operations and an accuracy change from 82.508% to 82.498%. [Tables 2–4, p. 8](https://openreview.net/pdf?id=11I4efr8nC#page=8) show matched early gains on two event datasets and a COCO improvement from 15.1 to 16.5 mAP at eight steps. All three matched terminal metrics are tied. Equal terminal accuracy can conceal different predictions on individual examples.

## Why reviewers withheld credit for the mechanism

- [kGZo](https://openreview.net/forum?id=11I4efr8nC&noteId=J19wk0eCHM) saw practical appeal but asked when later computation pays for itself compared with a static binary or ternary network. The reviewer wanted hybrid training clearly labeled, early decoding and figure identities explained, hardware evidence for this neuron, a firmer equivalence reference and a narrower novelty claim. The abstract does mention fine-tuning. The comparison table still needs explicit post-conversion budgets. The reviewer's search anecdote by itself cannot settle priority.
- [Exan](https://openreview.net/forum?id=11I4efr8nC&noteId=xgQTwmOZMU) credited early and adaptive accuracy but identified a decisive missing control. [Section 5.1, p. 7](https://openreview.net/pdf?id=11I4efr8nC#page=7) supervises only the first prediction. Future offsets can affect it through compensating initialization. A learned initial state or a simple compensated shared offset might therefore suffice. The reviewer also flagged conflicting compensation indices, missing schedule lengths, confidence selection and excluded operations. [Eqs. A4 and A7, pp. 14–15](https://openreview.net/pdf?id=11I4efr8nC#page=14) deserve a code check. For a tracer equal to the previous tracer plus a spike, the direct derivative is one and the total derivative adds spike dependence. The printed subtraction and subsequent cancellation require justification.
- [NrNq](https://openreview.net/forum?id=11I4efr8nC&noteId=W4UqNSdXY9) identified related initialization and temporal calibration methods including FTBC, asked how mismatch is defined and why full-parameter tuning is the relevant cost comparator. The reviewer challenged equilibrium assumptions and requested architecture-matched comparisons. [Lemma 2.1, p. 3](https://openreview.net/pdf?id=11I4efr8nC#page=3) does describe equilibrium as no further activity. [Appendix A1.2, PDF p. 13](https://openreview.net/pdf?id=11I4efr8nC#page=13) invokes accumulated-charge equivalence without testing the stopping criterion. [Figure 9 and §5.4, pp. 8–9](https://openreview.net/pdf?id=11I4efr8nC#page=8) do mention CNNs and hybrid networks. The missing result is a fair comparative suite on those architectures.

## The cheap test

The [chair](https://openreview.net/forum?id=11I4efr8nC&noteId=kv5CUZmWsu) singled out temporal necessity and priority. No response is archived. Under first-step supervision, perturb pairs of later offsets by opposite amounts while preserving their sum and initial compensation. If the first output stays fixed, those degrees of freedom cannot be identified from its loss alone. Train initial-only, shared compensated and independent schedules on the same checkpoint and data. Compare the entire accuracy–operation curve including injection and readout, then verify per-example discrepancies after measured convergence. Retain a useful early calibration result if schedules tie. Credit temporal structure only for an advantage that persists at intermediate exits.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer kGZo](https://openreview.net/forum?id=11I4efr8nC&noteId=J19wk0eCHM) | 60 | mixed | Questions the value of later steps versus a static model and asks for explicit retraining costs. Invokes a Google AI query on priority without supplying primary evidence for it. This concerns search, with no statement about review drafting. |
| [Reviewer Exan](https://openreview.net/forum?id=11I4efr8nC&noteId=xgQTwmOZMU) | 70 | substantive | Checks the sign of the tracer derivative and isolates how future offsets reach first-step supervision. Cannot tell which recurrence the implementation used. |
| [Reviewer NrNq](https://openreview.net/forum?id=11I4efr8nC&noteId=W4UqNSdXY9) | 60 | mixed | Names prior initialization and temporal correction work and presses the one-step equivalence question. Overlooks the equilibrium description and some architecture evidence. |

<!-- checked pages=1-18 reviews=all discussion=all -->
