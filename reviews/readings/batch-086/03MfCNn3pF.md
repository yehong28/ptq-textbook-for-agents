# PersonalQ — Select, Quantize, and Serve Personalized Diffusion Models for Efficient Inference

Coverage | Paper: pp. 1–17, all extracted text including references, through Fig. 7. Image comparisons are represented by captions only | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, no chair report archived and no decision archived

[ICLR 2026 manuscript · 03MfCNn3pF](https://openreview.net/pdf?id=03MfCNn3pF) · Unresolved in this archive

## Separate correct selection, preserved identity and actual cost

PersonalQ selects one personalized checkpoint from a reported 1,000. Check-in retrieves ten by description similarity, reasons over metadata, requests clarification if needed and rewrites references to the chosen trigger [§3.1](https://openreview.net/pdf?id=03MfCNn3pF#page=5). Trigger-Aware Quantization (TAQ) protects its subword span in cross-attention keys, values and attention weights while quantizing queries [Eqs. 4–5](https://openreview.net/pdf?id=03MfCNn3pF#page=7). The proposed mechanism starts with a different intervention. [Eqs. 1–3](https://openreview.net/pdf?id=03MfCNn3pF#page=6) perturb only one token’s K/V rows in a high-precision model. [Fig. 5](https://openreview.net/pdf?id=03MfCNn3pF#page=14) extends this to a two-piece trigger shared across three checkpoints. Single-site sensitivity motivates protection but does not determine its value amid errors everywhere else.

[Table 4](https://openreview.net/pdf?id=03MfCNn3pF#page=9) comes closer. With linear W8A8, protecting triggers moves FID from 15.83 to 11.04. With logarithmic W8A4 the change is 56.21 to 38.22. The latter still trails the [Table 1](https://openreview.net/pdf?id=03MfCNn3pF#page=7) full-precision FID of 10.96, and Table 1 itself reports 38.84 for TAQ W8A4. Clarify recipe differences before combining the tables. FID and text alignment leave subject identity open.

## What the reviewers ask

- [Kcte](https://openreview.net/forum?id=03MfCNn3pF&noteId=YFSuFNpwRu) doubts the connection between retrieval and precision assignment, asks for equally fragile ordinary tokens, trigger-free models, layer/head and tensor breakdowns and hardware measurements. There is a real interface through the mapped span, and Table 5 crosses the two modules. Evidence for synergy is weaker. At W8A8, adding Check-in lowers FID by 0.41 without TAQ and 0.71 with it. Those changes mix checkpoint choice and generation, with no uncertainty estimate.
- [B5Tg](https://openreview.net/forum?id=03MfCNn3pF&noteId=qiuWkGz332) asks why the Stylus comparator lacks its composition stage, how multi-adapter prompts fare and whether trigger-aware calibration alone suffices. [§4.1](https://openreview.net/pdf?id=03MfCNn3pF#page=8) describes cosine retrieval for Stylus, leaving full composition untested. Table 2 evaluates selection only. Table 1 compares quantizers, with shared weight procedures. The [calibration prompts](https://openreview.net/pdf?id=03MfCNn3pF#page=15) already contain triggers, which differs from explicitly optimizing calibration around the protected rows. The reviewer’s assumption that all checkpoints are LoRAs is unconfirmed by [Appendix A](https://openreview.net/pdf?id=03MfCNn3pF#page=11).
- [cBSy](https://openreview.net/forum?id=03MfCNn3pF&noteId=P8eaiMc2Y0) discloses LLM grammar, clarity and polishing assistance while claiming independent analysis and judgment. The reviewer alleges formatting manipulation and missing author disclosure, questions qualitative fidelity, NF4 coverage, the realism of timestamps, model scope and mixed-precision overhead. The duplicated mapping example is visible across pp. 5–6. The requested clarification example already appears in §3.1.3’s preceding selection step. The textual extraction cannot establish margin manipulation or visual degradation. The paper documents model use for descriptions, filtering and judging. The policy allegation is unverified here.
- [nQfr](https://openreview.net/forum?id=03MfCNn3pF&noteId=6Bqe71rjef) values the repository benchmark and requests related work, a second model family, concurrent latency, validation of the intent metric and a W4A4 failure discussion. [Table 9](https://openreview.net/pdf?id=03MfCNn3pF#page=14) gives API-stage timings including 38.43 seconds end to end for Gemini, leaving concurrent throughput and device memory under mixed precision unanswered.

## What survives dropping the edited review

The device audit, transfer beyond SD 1.5 and selection validity remain independently motivated. [Table 2 and §4.2](https://openreview.net/pdf?id=03MfCNn3pF#page=8) assign the 89.1% win rate to human comparison against random selection, 82.1% against Stylus and 4.42 to the automatic judge, reversing the attribution on [p. 3](https://openreview.net/pdf?id=03MfCNn3pF#page=3). Hold prompts, seeds and selected checkpoints fixed. Restore the same number of trigger, random and high-sensitivity ordinary rows separately, compare reference-subject similarity, and measure peak memory and latency with the actual mixed kernels. No response, chair or final outcome is archived.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Kcte](https://openreview.net/forum?id=03MfCNn3pF&noteId=YFSuFNpwRu) | 70 | substantive | Asks whether sensitivity follows special identity, rarity or layer position and requests measured memory. Understates the mapped-span interface and the existing component cross. |
| [Reviewer B5Tg](https://openreview.net/forum?id=03MfCNn3pF&noteId=qiuWkGz332) | 60 | substantive | Identifies the missing composition stage and proposes a calibration alternative. Treats the checkpoint repository as LoRA-specific without clear support. |
| [Reviewer cBSy](https://openreview.net/forum?id=03MfCNn3pF&noteId=P8eaiMc2Y0) | 60 | mixed | Reports polishing assistance and independent judgment. Checks a real duplication and deployment overhead, but the decisive formatting accusation cannot be verified from this source. |
| [Reviewer nQfr](https://openreview.net/forum?id=03MfCNn3pF&noteId=6Bqe71rjef) | 50 | mixed | Identifies W4A4 failure and concurrency as deployment limits. Offers little detail on the proposed validity checks. |

<!-- checked pages=1-17 reviews=all discussion=all -->
