# Q-resafe — Assessing Safety Risks and Quantization-aware Safety Patching for Quantized Large Language Models

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 18 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=VarjSNbij7#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=VarjSNbij7) · [Chair](https://openreview.net/forum?id=VarjSNbij7&noteId=OZ8y9BsbxO) · [Reject](https://openreview.net/forum?id=VarjSNbij7&noteId=VOqlTVj4CC)

## Does the risk estimate have a common denominator?

Q-resafe asks whether compressing an aligned language model compromises safety and whether a small correction can recover it. The paper tests four quantization and adaptation methods on two seven-billion-parameter models. Its training procedure automatically prefers each full-precision response over its compressed counterpart, then uses direct preference optimization (DPO) with periodically selected adapter parameters (§4, pp. 7–8). The training-free alternative keeps selected weights at higher precision (Table 4). These interventions have different storage and data costs.

[6mMQ](https://openreview.net/forum?id=VarjSNbij7&noteId=acZB9Kgs9m) spots three definitions of attack success rate (ASR) in Table 5 where Table 3 labels one. Appendix B describes selecting from 49 responses for one protocol. Comparing that result to a different protocol cannot isolate a quantizer effect. The [reply](https://openreview.net/forum?id=VarjSNbij7&noteId=OlokE3Pk4o) specifies ten training and 510 test examples and adds a larger mixture. This clarifies the ten-example split. Table 10 also has 50- and 100-example arms whose held-out sets need separate documentation.

[vSR8](https://openreview.net/forum?id=VarjSNbij7&noteId=yYYsBYaZ0T) questions the baseline shift, missing popular formats, risk scenarios, localization and post-hoc design. The [authors](https://openreview.net/forum?id=VarjSNbij7&noteId=HL7gk2Sntf) give three additional format results and [distinguish](https://openreview.net/forum?id=VarjSNbij7&noteId=0pIPNpSUxC) ordinary from altered evaluation. A mismatch remains. The four-bit Llama value 42.4 on p. 5 belongs to a different column than its paired full-precision 29.8 in Table 4. The [reviewer holds](https://openreview.net/forum?id=VarjSNbij7&noteId=6WE5JtyA1I) before the [revision summary](https://openreview.net/forum?id=VarjSNbij7&noteId=AqxAQjpAuo).

[Jb1g](https://openreview.net/forum?id=VarjSNbij7&noteId=VJ7AvSoKC3) asks to narrow priority and examine temperature and saturation. The [reply](https://openreview.net/forum?id=VarjSNbij7&noteId=zCU9QWsLaD) and [revision](https://openreview.net/forum?id=VarjSNbij7&noteId=FB9qNWEI4T) concede prior assessments, with [acknowledgment](https://openreview.net/forum?id=VarjSNbij7&noteId=9RmgrdgseV). Table 7 supports greater risk with lower precision on that protocol. The claim of slowing deterioration below three bits fails for three of five methods, including Q-resafe.

## Is selecting weights the source of improvement?

[qMoU](https://openreview.net/forum?id=VarjSNbij7&noteId=EKdH1iMpLx) asks for technical context, calibration details, higher-precision retention and comparable scales. The [ablation](https://openreview.net/forum?id=VarjSNbij7&noteId=KVRnWo0Lxn) and [saliency explanation](https://openreview.net/forum?id=VarjSNbij7&noteId=7Lt5T0eONH) address part of this. The [reviewer raises the score](https://openreview.net/forum?id=VarjSNbij7&noteId=NvxQ9u7zG0) while retaining the benchmark objection. A [second evaluation](https://openreview.net/forum?id=VarjSNbij7&noteId=ijNIKyPkP2), [references](https://openreview.net/forum?id=VarjSNbij7&noteId=ZZP5AmWsVp) and [summary](https://openreview.net/forum?id=VarjSNbij7&noteId=dsEG0snR0T) do not resolve it. The Gemma baseline of 9.20 falls outside the declared one-to-five scale.

After the [authors defend specialization](https://openreview.net/forum?id=VarjSNbij7&noteId=xH4hAudV7V), [6mMQ acknowledges](https://openreview.net/forum?id=VarjSNbij7&noteId=i3LeEQpYiA) the [revision](https://openreview.net/forum?id=VarjSNbij7&noteId=c7ZqpbyL5q) and [raises the score](https://openreview.net/forum?id=VarjSNbij7&noteId=Y4Y8FH5SJB) while pressing for ordinary alignment controls. The [late comparison](https://openreview.net/forum?id=VarjSNbij7&noteId=tiOpn4aMuU) is telling. In the LLM-QAT rows DPO reports 1.5 ASR in 9.6 hours versus 1.6 in 1.2 hours for the patch. This supports investigating training cost. Table 8 varies fraction selected, leaving the value of selection itself unresolved.

The [chair](https://openreview.net/forum?id=VarjSNbij7&noteId=OZ8y9BsbxO) retains objections about evidence, prior work and experimental clarity. Compare random, fixed saliency and refreshed masks at equal time. Check the actual merged weights too. Equation 2 masks the product, whereas Algorithm 1 masks factor updates. Changing a single factor can affect many entries of the product. Measure edits outside the target and benign over-refusal alongside matched safety outcomes.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [6mMQ](https://openreview.net/forum?id=VarjSNbij7&noteId=acZB9Kgs9m) | 80 | substantive | Cross-checks metric definitions and data sources, reads the cited predecessor and insists on component controls after revision. Initially accepts unequal metric scales. |
| [vSR8](https://openreview.net/forum?id=VarjSNbij7&noteId=yYYsBYaZ0T) | 70 | substantive | Locates inconsistent baseline values and missing common formats. The unchanged score has no further rationale. |
| [Jb1g](https://openreview.net/forum?id=VarjSNbij7&noteId=VJ7AvSoKC3) | 60 | mixed | Prompts a useful precision sweep and a narrower priority claim. Duplicates a precedent and leaves saturation unverified. |
| [qMoU](https://openreview.net/forum?id=VarjSNbij7&noteId=EKdH1iMpLx) | 70 | substantive | Proposes a retention control and separates benchmark prevalence from sensitivity. Gives no common effect scale. |

<!-- checked pages=1-22 reviews=all discussion=all -->
