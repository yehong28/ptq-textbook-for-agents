# SANTA++ — Sampling Attention through Representative Keys

Coverage | Paper: pp. 1–32 of 32 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Zy2sTjYfKj#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Zy2sTjYfKj) · [Chair](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=hWFuBNQ5mj) · [Reject](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=QHKtdzKl12)

## Did the representative win, or did the grouping change?

SANTA++ tries to find useful prompt tokens without first reading every key. It partitions keys into groups, then into teams around actual members. The query scores one member per team. Team size and that score determine which teams to sample without replacement. All selected members receive exact attention scores. The algorithm divides each team’s contributions by its conditional inclusion probability. The numerator and denominator are individually unbiased in exact arithmetic. Their ratio generally remains biased (pp. 3–4, 13–14).

Equation 2 shows that exponentiating a mean logit underestimates average exponential mass. That inequality cannot rank two routing policies. The original comparison changes both the grouping and representative (Table 1 and p. 17). Nor do logical reads measure resident memory. The timed 32k operator takes 63.52 versus 107.33 microseconds but requires 71.98 MiB of additional persistent storage per layer in this version (pp. 8, 28–29).

## Three reviewers changed the test

[inPe](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=12qOBLlFLz) asks to freeze teams, vary the representative and switch correction off. The [reply](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=SRlFSBnlmP) reverses the routing result. Centroids give lower divergence on all three diagnostics. On RULER-8k leaders score 84.16 at 24.97% reads, centroids 83.02 at 24.02%, random members 77.28 at 24.56%. Correction adds 1.24 points at 8k and costs 2.23 at 32k. The authors also clarify that four runs per LongBench prompt stay together in the bootstrap. After an [update request](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=YyisXYd8fq), [inPe maintains the rating](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=ozNw2szC5c), questioning which ingredients still earn credit and whether the expensive retrieval settings save time. The [final reply](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=jLsUbndPLd) accepts the mixed component results.

[ZxsU](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=sbxnO9zEkK) asks why retrieval fails and requests physical traffic, peak allocation, sensitivity and complete timings. [The authors](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=C5rcbJM54L) report a 70.6% traffic reduction in a profiled operator and equal peak memory because prefill dominates after eliminating the duplicate cache. In a 50-prompt diagnostic with 32 selected teams, forcing answer-containing teams raises MK-NIAH-3 from 16% to 66%. Routing by exact team mass reaches 94%. Finer teams raise access by over ten points on two tasks for under two points of accuracy. ZxsU [stays positive](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=zxbMeRXl8w), [acknowledged here](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=lDeRp6YQIi).

[7G4y](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=gv6FE5V8VL) connects the fast kernel’s budget to the weakest accuracy setting. [New results](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=MUsqS75PHo) at contiguous budget 1024 give 1.38× operator acceleration and 79.40 RULER versus 83.51 dense. Quest needs more reads at similar accuracy. Simulated MagicPIG is close. The authors defer learned selection and quantized caches. [7G4y raises the score from one to two](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=iZ7obT9ekj) while flagging an accuracy gap at the fastest whole-model setting. After [acknowledging this](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=tc6kezM7ga), the [authors](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=Qm7hSbbmIw) report 1.232× decoding and 1.032× full-request speed at batch eight with INT4 weights and FP16 cache. The matched accuracy difference on 93 prompts has a 95% interval of −6.05 to +3.61 points. INT4 batch-one decoding slows to 0.81×.

## A stronger narrower question

The [chair](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=hWFuBNQ5mj) credits the measurements and rejects. The strongest lead is the difference between forced-answer and exact-mass selection under an identical team count. What other context does the latter recover? An oracle that scans all keys can localize a failure even though it defeats the proposed savings.

Revised experiments above come from the discussion. Page 9 discloses AI assistance with writing, software, mathematics, method development and interpretation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ZxsU](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=sbxnO9zEkK) | 60 | substantive | Connects packed copies and difficult retrieval to requests for physical measurements and sensitivity. The follow-up gives little detail on remaining limitations. |
| [inPe](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=12qOBLlFLz) | 80 | substantive | Designs a fixed-membership control that reverses the routing result and rechecks correction at both lengths. The reassessment slightly understates the displayed 1.14-point leader advantage. |
| [7G4y](https://openreview.net/forum?id=Zy2sTjYfKj&noteId=gv6FE5V8VL) | 80 | substantive | Aligns kernel and accuracy budgets and then spots the precision mismatch in the new evidence. The initial summary pairs 98.54% retention with too wide an access range in Table 4. |

<!-- checked pages=1-32 reviews=all discussion=all -->
