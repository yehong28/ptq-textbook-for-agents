# Replicate and Quantize — A Plug-and-Play Strategy for Load Balancing in Sparse Mixture-of-Experts LLMs

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 12 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0wfmHoKQX6#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=0wfmHoKQX6) · [Chair](https://openreview.net/forum?id=0wfmHoKQX6&noteId=bNivfsAbmz) · [Reject](https://openreview.net/forum?id=0wfmHoKQX6&noteId=QgVuIeD0Zp)

## When an expert finishes earlier and its GPU finishes later

At inference time, the expert worth copying receives many tokens. The one worth compressing can lose precision cheaply. Replicate and Quantize aims to pay for a half-size copy of the former by halving the latter’s weights (Algorithms 1–3, pp. 5–7). These are distinct decisions even if usage and sensitivity correlate. The sensitivity rule needs clarification. Page 5 describes averaging weights corresponding to the smallest Wanda scores. Algorithm 2 sorts descending and averages selected scores. Definition 3.3 invokes reciprocals. None is automatically equivalent to the removal loss in §3.3.

Definition 3.1 measures peak expert load divided by mean load. Table 3 shows DeepSeek MoE on MMLU improving from 3.7359 to 2.8222 while accuracy changes from .4472 to .4467. The streaming test uses ten partitions of MMLU-derived traffic (pp. 8–9). Neither result measures latency.

## Trace the extra thirteen tokens

[Dy55](https://openreview.net/forum?id=0wfmHoKQX6&noteId=VnF9TqwRmp) challenges dataset averaging, device placement and novelty. The [reply](https://openreview.net/forum?id=0wfmHoKQX6&noteId=ER9LSMdpQR) describes random splitting and distinguishes prior systems. [Dy55 follows up](https://openreview.net/forum?id=0wfmHoKQX6&noteId=lpB48EdcGw) with FasterMoE dynamic shadowing and asks which expert-parallel runtime was used. The [authors disclose simulation](https://openreview.net/forum?id=0wfmHoKQX6&noteId=mXkCXIefwG), report [batch-level improvements](https://openreview.net/forum?id=0wfmHoKQX6&noteId=ra3YjLpJvZ) and illustrate a speed claim. Suppose four experts receive 18, 30, 25 and 7 tokens. Split the 30 into 17 and 13. Under linear scaling the authors now count 25 as the bottleneck.

[Dy55’s counterexample](https://openreview.net/forum?id=0wfmHoKQX6&noteId=IHOSZgMZvj) asks where the 13 go. With the 18 on one GPU the device maximum becomes **31**. With the 7 it becomes 25, assuming serial execution on each device, identical rates and negligible communication. There is another ambiguity. Counting five physical experts changes the mean from 20 to 16, so the stated imbalance ratio would rise from 1.50 to 1.5625. Keeping four logical identities leaves the original counts intact. Specify the accounting unit, placement and per-batch times before translating this metric into speed.

[CGsx](https://openreview.net/forum?id=0wfmHoKQX6&noteId=r1SFVbXx3e) spots reversed axes and asks whether routing transfers across tasks. The [reply](https://openreview.net/forum?id=0wfmHoKQX6&noteId=fA4QPUIgGC) calls for per-task calibration and reports WikiText byte perplexity 17.2096 versus 17.2826. Its heading acknowledges slowdown, while the [next reply](https://openreview.net/forum?id=0wfmHoKQX6&noteId=OxCkv8VOBs) predicts acceleration using the example. [CGsx](https://openreview.net/forum?id=0wfmHoKQX6&noteId=2QzpEpGblv) rightly asks for measurements.

[UpDR](https://openreview.net/forum?id=0wfmHoKQX6&noteId=aQpQIHzb9X) elicits [precision details](https://openreview.net/forum?id=0wfmHoKQX6&noteId=wINebkHDs2), FP32 to FP16 on Switch and FP16 to eight bits on Llama and DeepSeek, and [adjusts the score](https://openreview.net/forum?id=0wfmHoKQX6&noteId=RXvAPFVoX3). [5vEp](https://openreview.net/forum?id=0wfmHoKQX6&noteId=w3wMLjAknZ) [raises to five](https://openreview.net/forum?id=0wfmHoKQX6&noteId=VJYErBwO4X) after [ablations](https://openreview.net/forum?id=0wfmHoKQX6&noteId=tml4q2JZrv) and clarification that shared experts are excluded. Table 1 already covers tuning. The [expanded comparison](https://openreview.net/forum?id=0wfmHoKQX6&noteId=XWx94ZsWnO) is mixed. Quantizing all Switch-8 experts beats the proposal on Winogrande (.5185 versus .4917) and loses on PIQA (.5490 versus .5832). A precision-matched random donor with identical replica placement would isolate the ranking rule. The [chair](https://openreview.net/forum?id=0wfmHoKQX6&noteId=bNivfsAbmz) cites incomplete systems evidence and contribution despite the [summary](https://openreview.net/forum?id=0wfmHoKQX6&noteId=cobcsfPHfv) and [worked example](https://openreview.net/forum?id=0wfmHoKQX6&noteId=G00tzGp78B).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [UpDR](https://openreview.net/forum?id=0wfmHoKQX6&noteId=aQpQIHzb9X) | 50 | mixed | Requests precision and ablations, then changes the assessment. Offers little analysis of whether equal weight storage implies equal peak memory. |
| [CGsx](https://openreview.net/forum?id=0wfmHoKQX6&noteId=r1SFVbXx3e) | 70 | substantive | Catches the axis inversion and separates quality on new tasks from measured efficiency in follow-up. Initially conflates expert-selection and load-balancing baselines. |
| [Dy55](https://openreview.net/forum?id=0wfmHoKQX6&noteId=VnF9TqwRmp) | 80 | substantive | Reconstructs the device schedule, challenges the toy arithmetic and obtains disclosure of simulation. One placement is a counterexample to guaranteed improvement, leaving others viable. |
| [5vEp](https://openreview.net/forum?id=0wfmHoKQX6&noteId=w3wMLjAknZ) | 60 | substantive | Identifies the special case of shared experts and asks for correlations beyond one block. Misses Table 1 and does not pursue the requested correlations after rebuttal. |

<!-- checked pages=1-12 reviews=all discussion=all -->
