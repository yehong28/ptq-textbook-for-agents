# Rescue Vector — Bringing Quantized Reasoning Back on Track

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 13 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=9RG3pdm8Zw#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=9RG3pdm8Zw) · [Chair](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=Ejl6rlDVRk) · [Reject](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=CReUS6CsJw)

## Which failure is the intervention rescuing?

A failed answer can share most of its reasoning with a successful answer. The authors ask whether the changes that precede failure have a common component that one can add back at inference. Equations 1–3 (pp. 4–5) average differences between answer-span FFN outputs from independently generated BF16-correct and bitsandbytes FP4-wrong runs. The chosen layer receives a constant offset before residual addition. Construction requires 29–330 failures per setting, followed by a sweep over layers on 100 separate development examples per model and task (Appendix A.3–6, pp. 15–16). The deployed vector takes 5–8 KiB. The deployment footprint says little about the expense of finding it.

Two meanings of recovery coexist. On Llama-3.2-3B, Table 1 (p. 7) closes about 93% of the gap in average accuracy, from 67.42 to 71.79 against 72.11. Section 5.3.1 reports that 43.50% of the analyzed failures became correct. The second statistic tracks individual cases and uses four tasks after excluding formatting and extraction failures (p. 16). The first uses five task averages and includes gains where BF16 also failed.

## What the reviewers separated

- [V4Rc](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=csArNbAJHV) questioned whether independently generated text, correctness or quantization produced the observed alignment. [Forcing both models through the same reference text](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=86M7xrwY2F) retained gains of 2.14 points on Llama PIQA and 0.76 on Qwen GSM8K. Failure pairs also beat unfiltered, both-correct and generic correctness contrasts at matched budgets on three GSM8K models. [Additional checks](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=rs38GaKiHr) found split-half cosines of 0.945–0.960 under common continuations, 90.75 ± 0.08 accuracy over three construction and development seeds in one setting, and 0.54% measured latency overhead. This weakens the content-only explanation. Table 15 (p. 19) still selects a fresh layer per target quantizer.
- [o3wJ](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=2UIqmZTE4u) asked why a fixed magnitude should suit already correct examples, why reversing the vector sometimes helped, and whether the effect extended beyond reasoning. [Projections](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=QQVnqe85cu) clustered near one on **failures**. They cannot identify the ideal dose on successes. [Three more seeds](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=v889sQXOhK) lost the reverse-direction gain. SST-2 improved with its own construction procedure. Table 16 (p. 19) favors unit strength in the aggregate while GSM8K peaks at 0.75.
- [LeWs](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=AIYcTSzd9R) wanted matched steering, open-ended tasks, transfer without tuning, uncertainty and both directions of answer changes. [MATH-500 gains](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=cVcfwoKU24) and [fixed-layer transfer](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=NU24QqN1Kd) support wider use. [Matched comparisons](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=JruLuZ2rgt) favor the method over both steering baselines on each model’s five-task average. Against the strongest quantizers, all three reported Qwen intervals include zero. [LeWs maintained weak reject](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=QCvkahvpsc) after seeing 322 fixes alongside 211 newly wrong answers on Qwen2.5-7B. [Later comparisons](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=uw8DqBdAUH) report more newly wrong answers for AWQ, HQQ and Quanto relative to FP4. That reply also attributes changes to generation seed alone, in tension with the deterministic decoding specified on p. 15.

## Verdict and transferable lesson

The [chair](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=Ejl6rlDVRk) valued the controls and the transition counts while retaining doubts about breadth and comparative advantage. For an existing frozen installation, compare interventions on identical weights. For a fresh deployment, compare the best available packages. The same evidence can support the first choice and leave the second open. Ask how costly a regression is relative to a fix. On these counts the net benefit vanishes if a newly wrong answer costs about 322/211 ≈ 1.53 times as much as a repair is worth.

## What the supplement changes

Tables 11–13 (p. 18) make layer selection concrete. On Llama-3.2-3B, accuracy spans 62.72 at layer 6 to 73.52 at layer 24. A fixed vector at a poorly chosen depth can easily erase a model’s gain. Case 6 (pp. 23–24) shows FP4 correctly naming a transfer of five cards yet leaving it out of the running total. The corrected answer explicitly recomputes the total after each transfer. All eight appendix examples illustrate successful rescues. To determine whether this particular change in reasoning is characteristic, annotate the same transitions in newly wrong and unchanged answers, blind to which condition produced each trace.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [LeWs](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=AIYcTSzd9R) | 70 | substantive | Asks for reversals in both directions and transfer without tuning. Reassesses whether the new evidence addresses the original scope. |
| [V4Rc](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=csArNbAJHV) | 70 | substantive | Separates the text each model generates from the effect of quantization itself and asks for a comparison on a shared trajectory. |
| [o3wJ](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=2UIqmZTE4u) | 70 | substantive | Notices that reversing a correction can help and asks what a fixed strength does to already correct answers. |

<!-- checked pages=1-26 reviews=all discussion=all -->
