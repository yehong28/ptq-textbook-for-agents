# Beyond Accuracy — Prefix-Invariant Realizations of Low-Precision Fast Matrix Multiplication

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 17 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=G2OzTLXfSh#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=G2OzTLXfSh) · [Chair](https://openreview.net/forum?id=G2OzTLXfSh&noteId=kdkO5Q0Hi2) · [Accept](https://openreview.net/forum?id=G2OzTLXfSh&noteId=k9oNw223hG)

## Accuracy conceals changes between two wrong answers

A causal mask cannot repair dependence introduced elsewhere. Rounded block sums in fast matrix multiplication can violate prefix invariance. In the controlled Qwen experiment, replacing later text leaves the target, prefix, shapes and execution plan fixed. Of 14 OpenBookQA answers that change with one repaired implementation, nine move between wrong answers, three lose credit and two gain it (pp. 4–5, 18–20). Net accuracy moves by one item. Row-local controls change no choices. The authors instead certify bitwise agreement with a specified row-local integer operator by requiring bounded exact arithmetic, group alignment and identical rescaling and accumulation (pp. 7, 13–15). Page 10 discloses AI assistance through experiments, proofs and writing. Separate code and [revisions](https://openreview.net/forum?id=G2OzTLXfSh&noteId=NHsAIl2RcU) were outside this reading.

[GmGk](https://openreview.net/forum?id=G2OzTLXfSh&noteId=Fb9Q4Pd8eu) asks whether discrete multiple choice exaggerates sensitivity and how multiplication count translates to service cost. The [reply](https://openreview.net/forum?id=G2OzTLXfSh&noteId=5f4htAFcmJ) reports that free-text answer changes can exceed first-token changes and adds end-to-end measurements. [Raises](https://openreview.net/forum?id=G2OzTLXfSh&noteId=aAOe13SYcs). The ethics flag carries no explanation in the archive.

[hnnv](https://openreview.net/forum?id=G2OzTLXfSh&noteId=qX5hOHcvfD) asks whether the experimental arithmetic matters beyond the authors’ implementation and how to afford full-range correction. [External checks](https://openreview.net/forum?id=G2OzTLXfSh&noteId=aJ8gH77xpI) include one model-level and one multiplication-only result. The new serving path avoids correction by changing from two levels with code bound 31 to one with bound 63. [Maintains](https://openreview.net/forum?id=G2OzTLXfSh&noteId=sbKsb5kN4e).

[bcVA](https://openreview.net/forum?id=G2OzTLXfSh&noteId=JUjaYpr3W3) requests a decomposition of the 27.9× slowdown and asks how representative three layer slices are. [Reprofiling](https://openreview.net/forum?id=G2OzTLXfSh&noteId=pV6AscIGI2) shows products alone take 1.91×, decoding brings this to 2.35× and in-kernel block sums to 27.6×. Dense overflow correction across layers costs 2.01–2.19 times classical multiplications, above 1.43–1.71 on the sampled slices (p. 23).

[xyDx](https://openreview.net/forum?id=G2OzTLXfSh&noteId=qtXaMTnkiJ) catches finer integer weight scales across Appendices B and D. [Matching scales](https://openreview.net/forum?id=G2OzTLXfSh&noteId=t0p35st5IW) leaves full-range integer excess NLL below FP8 on three of four models. The [served configuration](https://openreview.net/forum?id=G2OzTLXfSh&noteId=7SBFgcjDQX) uses a different scale layout.

[2Dh4](https://openreview.net/forum?id=G2OzTLXfSh&noteId=rgB35hi9BA) presses on [group alignment beyond overflow](https://openreview.net/forum?id=G2OzTLXfSh&noteId=KpFOTKlYZz), [systematic bias](https://openreview.net/forum?id=G2OzTLXfSh&noteId=rwESLcejax), [sign variants and isolation](https://openreview.net/forum?id=G2OzTLXfSh&noteId=kDUGCOfkk6). No directional preference for the scored answer is detected. [Raises but identifies new confounds](https://openreview.net/forum?id=G2OzTLXfSh&noteId=XaThNvEdAE). The [matched follow-up](https://openreview.net/forum?id=G2OzTLXfSh&noteId=VJUUbiNhEV) reports that eight chunks cannot resolve the quality gap after giving FP8 the same preprocessing. Longer paired tests favor the served path on two models. Throughput exceeds identical-code classical int8 by 4.3–6.7% on two prefill-heavy workloads on H20. The [chair](https://openreview.net/forum?id=G2OzTLXfSh&noteId=kdkO5Q0Hi2) cites 1.2–5.6% over FP8. [Accepted](https://openreview.net/forum?id=G2OzTLXfSh&noteId=k9oNw223hG). Preserve those denominators and the hardware limit. The [closing summary](https://openreview.net/forum?id=G2OzTLXfSh&noteId=0OOPA3TpEW) supports neither a universal speedup nor attribution to the original 49-product implementation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [GmGk](https://openreview.net/forum?id=G2OzTLXfSh&noteId=Fb9Q4Pd8eu) | 60 | substantive | Poses a plausible discretization alternative and revises. Gives little explanation of what changed. |
| [hnnv](https://openreview.net/forum?id=G2OzTLXfSh&noteId=qX5hOHcvfD) | 60 | substantive | Interrogates dense versus sparse correction costs and actual deployments. Accepts a different one-level solution. |
| [bcVA](https://openreview.net/forum?id=G2OzTLXfSh&noteId=JUjaYpr3W3) | 70 | substantive | Isolates the three-slice sampling assumption and asks where the slowdown enters. No follow-up on the revised implementation. |
| [xyDx](https://openreview.net/forum?id=G2OzTLXfSh&noteId=qtXaMTnkiJ) | 70 | substantive | Finds the scale-granularity mismatch across appendices and requests cost accounting. Does not revisit the new granularity. |
| [2Dh4](https://openreview.net/forum?id=G2OzTLXfSh&noteId=rgB35hi9BA) | 80 | substantive | Separates directional bias from mere instability and rechecks confounding preprocessing after new evidence. The original claim of unchanged accuracy overlooks a one-item shift. |

<!-- checked pages=1-25 reviews=all discussion=all -->
