# How much of a review should we trust?

[Research chapters](../core/research.md) · [Review index](readings/reviewers.md) · [All review IDs](readings/reviewers.tsv) · [Reading coverage](readings/coverage.md)

**Our question is whether a person probably did the intellectual work of the review.** That includes deciding what matters, checking evidence and forming an evaluation. A person can do those things and use a tool for translation. A person can also approve text they did little to check. The public discussion rarely tells us which happened. In particular, it cannot generally establish who typed the words or whether a review was wholly unaided.

The percentages are rough editorial guesses about human-led reasoning. We do not have verified labels, a representative base rate or a calibrated detector. **50% means we cannot tell.** A 70% entry means we lean toward human-led reasoning. It does not imply that 70 out of 100 such entries would pass an independent audit. Keep the written reason with the number. The reviewer's own confidence field describes something else.

## Two independent judgments

| Human-led estimate | How to interpret the evidence |
|---|---|
| 80% | Unusually strong, specific engagement, such as an independent check followed through a disputed revision, or a credible process account corroborated in discussion. Assistance remains possible. |
| 70% | A concrete reconstruction, technical counterexample or discriminating follow-up that goes beyond repeating the paper. A capable tool could still produce it. |
| 60% | Modest evidence of situated judgment, often a specific trade-off or a relevant response to new evidence. |
| 50% | Undetermined. Generic objections, style, a terse confirmation, silence and an unsubstantiated accusation cannot settle authorship. |
| 40% or 30% | Some evidence pointing toward delegated reasoning, such as a reported process concern reinforced by a content failure or a specific disclosure. Record the source and plausible alternative. A flag alone does not establish machine authorship. |

**Substantive** means a concern or piece of praise materially changes how to evaluate the idea, mechanism, result or deployment. **Mixed** joins a real issue to weak or mistaken parts. **Superficial** mainly concerns incidental details without showing why they affect the claim. **Misplaced** refers to a different paper. **Unclear** means too little evidence to assess the value. A short numerical check may be the best review in a thread. A fluent, long summary may contribute almost nothing.

Use the paper and any reply to test the review. Distinguish *already addressed in the submission*, *addressed in rebuttal*, *still open* and *impossible to check*. Look for explicit process statements, then for acts of judgment that can be independently checked. A reviewer who re-reads a revised table and changes one conclusion while explaining why another remains unresolved supplies more evidence than a score change alone. We apply the same scale across years. The concern about recent papers motivates extra scrutiny, without prejudging a particular review by its date. More complete discussion archives also make engagement easier to see.

## What the archive can actually tell us

- [Row 351, chair report](https://openreview.net/forum?id=qUpUiOSDpP&noteId=GN5Bj8ftck) reports flags on two reviews. One reviewer described forming the judgment first and using AI for translation. The other reportedly offered no response. Those declarations are available secondhand. Remove both disputed reviews and the third still asks for missing controls. The [paper record](readings/batch-014/qUpUiOSDpP.md) checks a separate limit on what was measured.
- [Row 372, chair report](https://openreview.net/forum?id=yY5TDfUS8V&noteId=0uZ5xfdyyt) reports an AI-use explanation and gives weight to the subsequent discussion. The precise workflow cannot be inferred from the chair's approval. [Read the case](readings/batch-015/yY5TDfUS8V.md) for the distinction between accuracy and deployment cost.
- The chairs for [row 363](https://openreview.net/forum?id=vTzM83OUJn&noteId=0W1C76cwLv) and [row 364](https://openreview.net/forum?id=vy1szamWxJ&noteId=7LSioGI73O) disclose help retrieving and drafting. These statements concern the **chair notes**. They say nothing about the authorship of the individual reviewer reports.
- In [row 33](https://openreview.net/forum?id=LoTA2X1BKF&noteId=LVz0m2k5o8) the chair reports an unresolved flag on one review. A different reviewer requests a new comparison. Use that exchange to examine the experiment on its own merits.
- [A reviewer discussing language and rewriting](https://openreview.net/forum?id=Jx6ZFrztDl&noteId=23N536r7az) acknowledges a flag. A [later message](https://openreview.net/forum?id=Jx6ZFrztDl&noteId=ZPbpSRN5M5) reports completing the rewrite. It leaves the origin of the reasoning open. The [recalibration experiment](readings/batch-020/Jx6ZFrztDl.md) still matters. With disjoint data the new score ties the WikiText-calibrated comparator at 34.76 on Llama. Combining them yields 35.42. An additional signal may be useful even when its standalone lead disappears.

### When a positive report gets the study wrong

In [GenoArmory](readings/batch-048/XXNh0JfsDN.md), [ptyu](https://openreview.net/forum?id=XXNh0JfsDN&noteId=oDBBMlhtJY) gives an 8 and describes more than twenty models and an optimization module. The paper evaluates five models and asks a different question. The report gets **50% · mixed**. There is strong evidence against relying on its main endorsement, little evidence about how the text came to be, and value in the questions that led to additional experiments. These are three different conclusions.

[TVsB](https://openreview.net/forum?id=XXNh0JfsDN&noteId=Ufg0h9frdh) gets **70% · substantive** for deriving a contradiction at the no-intervention limit. Test the [corrected formula](https://openreview.net/forum?id=XXNh0JfsDN&noteId=TYZCC3WVwK) on a table the reviewer did not mention. The main pair sums to 100%. In [the appendix](https://openreview.net/pdf?id=XXNh0JfsDN#page=28) the corresponding pair sums to 106.38%. The later [score increase](https://openreview.net/forum?id=XXNh0JfsDN&noteId=3JbQ31NaP7) is evidence of persuasion. It cannot certify the remainder of the manuscript.

### Does an error survive because several people mention it?

In [Spiking Brain Compression](readings/batch-052/vHQ1QJ5TIS.md), [ekBv](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=jqya2Pegwp) gives a 6, with self-reported confidence 4, describing neurogenesis, a three-phase training procedure and a visualization of changing connections. [The algorithm](https://openreview.net/pdf?id=vHQ1QJ5TIS#page=5) allocates sparsity, ranks weights and compensates the survivors after training. The [authors' reply](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=9eLyH8SeTK) adopts the language of phases while explaining one-shot compression. The [chair](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=fZQNFyIMA9) cites this reviewer in support of a concern about guarantees. A real question about the surrogate's accuracy remains. The imagined training procedure has acquired no additional evidence.

This is **50% · mixed**. We can identify the mismatch much more confidently than its cause. Trace each premise back to its first appearance. An author politely accepting a question's vocabulary and a chair summarizing it are two opportunities for a mistake to propagate. Neither supplies independent corroboration. The separate [question about calibration](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=vhlLLiGboJ) produces [a very useful negative result](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=rgl1u4UkAB). The authors emphasize that the standard deviation stays below two points. The mean changes by 14.40 points across calibration sizes.

### When the chair and authors disagree about a score

In [DeltaMix](readings/batch-052/tXEA2cwHum.md), [yi6X](https://openreview.net/forum?id=tXEA2cwHum&noteId=K3wnKwa2aw) criticizes a residual quantizer and a layer reweighting method. [The authors](https://openreview.net/forum?id=tXEA2cwHum&noteId=sGpOsA9MJ6) point out that neither is part of the algorithm. Their [later account](https://openreview.net/forum?id=tXEA2cwHum&noteId=fVXjeSk3b3) says this reviewer went from 2 to 6. The [chair](https://openreview.net/forum?id=tXEA2cwHum&noteId=S3Vmtkt8AE) explicitly says 2 to 2. There is no direct follow-up from this reviewer in the archive. Mark the change unknown. By contrast, [g1TA](https://openreview.net/forum?id=tXEA2cwHum&noteId=ZNVyapxxAJ) confirms raising a score in person. Only the direction is firsthand.

The first report gets **50% · mixed**. Its question about applying compressed factors without materializing a dense delta makes sense even after discarding the misidentified method. Cross out every statement that depends on the mistaken reading. Keep the surviving question and [the answer about direct application](https://openreview.net/forum?id=tXEA2cwHum&noteId=qZUZqGnrXl). This is a way to extract value even when the writer's process and final position remain obscure.

### Read the speaker's words first

The [process statements](readings/provenance.md) distinguish reviewer self-reports, notifications described by chairs, chair use, unverified suspicion and denials. These are targeted checks of the discussion record. Entries marked pending still need full paper context. For instance, a 2026 reviewer describes language editing, two 2027 reviewers describe both analysis and editing, and three others disclaim generation or use. Similar disclosures do not establish that two signatures belong to the same person. A generic reminder to disclose tool use is not a flag against anyone.

**A case where removing the flagged review leaves the central lesson intact.** In [the compositionality study](readings/batch-032/BF2ySBHQJP.md) the [chair](https://openreview.net/forum?id=BF2ySBHQJP&noteId=wqTIs30P3F) explicitly considers the case without 6RxM. [Hwki](https://openreview.net/forum?id=BF2ySBHQJP&noteId=uPu2LYNuaz) independently asks whether the diagnostic predicts a selector's gain on unseen configurations without using the gain itself. Check the definition. One criterion already incorporates the advantage of remeasurement. It can summarize an observed failure, but using it to decide whether to pay for remeasurement would require doing the expensive work first. A prospective predictor also has to improve on knowing the budget alone. The chair reports a negative test of that comparison. The underlying reply is missing.

The [flagged report](https://openreview.net/forum?id=BF2ySBHQJP&noteId=a6y82pJTm4) raises a different question worth preserving. Can one afford a single refresh of the ranking? With 48 layers and 12 removals, complete remeasurement takes 48 + 47 + … + 37 = 510 configuration evaluations. Refreshing once halfway takes 48 + 42 = 90. We can check the cost without trusting the report. The performance at 90 remains a research question.

### Would we trust the authors to identify a human?

Consider two cases with opposite reactions. In [a ranking study](readings/batch-029/0F0TtaLoHM.md), the [authors](https://openreview.net/forum?id=0F0TtaLoHM&noteId=0y2uWAhQbV) volunteer that a positive review seems recognizably human. In the same reply they show that the reviewer's robustness concern uses an ablation as though it were the full model. One variant's AUROC falls from .7585 to .2484. The proposed model moves from .7557 to .7576. Personal appreciation does not authenticate the text or resolve the arithmetic.

In [QR-Adaptor](readings/batch-086/1jXc6SHcUV.md) four critical reports prompt an [author protest](https://openreview.net/forum?id=1jXc6SHcUV&noteId=gxMJ1iLQfF) alleging automated reviewing. The authors give four examples. Two reveal genuine oversights. The paper includes both GSM8K and a stage-removal experiment. But the reviewer asking about a kernel also asks what distances it induces. The table names one kernel and the flowchart names another. The reviewer asking about ranks explicitly distinguishes what the experiments show from what the algorithm permits. No public reply supplies the rank allocations. This is an earlier cycle, with no archived decision.

**Replace “did they read it?” with a question that has an observable answer.** For each alleged omission, write the exact object requested. Look for the object itself, the name of the object, and a nearby experiment answering a different question. A table headed “ablation” might answer which solver stages help while saying nothing about whether two search variables need to be varied jointly. Keep both the genuine reading error and the surviving demand. Apply this to praise as well as criticism.

The source of a hyperlink is a weaker clue still. The archived [LoPRo report](https://openreview.net/forum?id=YEgnvoxZLq&noteId=WOanW8KdHs) includes reference URLs with a ChatGPT referral parameter. A person could have found or copied a link that way. That parameter cannot tell us who read the reference, wrote the analysis or made the recommendation.

## What to do with a suspect review

**Discard a mismatched argument at any confidence.** In [TraceGate](readings/batch-031/7zDzdnMh1m.md), [one review](https://openreview.net/forum?id=7zDzdnMh1m&noteId=jubSPWgAct) starts on the right subject but criticizes an unrelated method. The [chair excludes it](https://openreview.net/forum?id=7zDzdnMh1m&noteId=QSneDgeByd). A human could have pasted material from another assignment. Count zero evidence against the paper from those passages. Keep the [independent question](https://openreview.net/forum?id=7zDzdnMh1m&noteId=hgVBUsHtI4) about why three posted observations all look much worse than the reported average. The [reply](https://openreview.net/forum?id=7zDzdnMh1m&noteId=M1NJBdSSSh) says the authors posted the three smallest gains. Ask for the selection rule before inferring how often an example occurs.

**Keep a checkable challenge even when a notification exists.** In [SuBitKV](readings/batch-033/I9sF2v1sOi.md) a reviewer [points out](https://openreview.net/forum?id=I9sF2v1sOi&noteId=5okD522rTJ) that the answer tests a more generous rate than the headline. The [final comment](https://openreview.net/forum?id=I9sF2v1sOi&noteId=JqbrZjs97s) reports two late video failures and mentions notifications without identifying the recipients. We can check the rate mismatch in the exchange. We lack the clips to check the two observations, and two examples cannot estimate frequency. No one inherits a provenance penalty from a forum-wide remark.

**Ask what remains if every review disappears.** In the [outfit retrieval study](readings/batch-034/LeP7I1JSPm.md), the [chair](https://openreview.net/forum?id=LeP7I1JSPm&noteId=kBVxPaUdpY) reports notices on all three reviews. Their basis is unavailable. Set all three aside. [Table 6](https://openreview.net/pdf?id=LeP7I1JSPm#page=13) still shows 104.8% retention for shoes. How can a rough search exceed 100% of an exhaustive one? It sometimes drops a distractor, moving the correct shoe into the top ten. The ratio compares correct-item hit rates. It cannot tell us whether the approximate search reproduced the exhaustive ranking. [Table 4](https://openreview.net/pdf?id=LeP7I1JSPm#page=10) measures overlap directly. This distinction survives without a single reviewer. An assertion that three experts independently demanded the same experiment would have no such support.

**Read a review passage by passage.** In [FOCUS](readings/batch-035/Qn7QNDbK1o.md), [gxip](https://openreview.net/forum?id=Qn7QNDbK1o&noteId=AZ0tmTOyRz) asks a relevant question about matching the tokenizer. A later reference to patient graphs and gene predictions has no counterpart in the ultrasound paper. Drop it. [r5wY](https://openreview.net/forum?id=Qn7QNDbK1o&noteId=XQVCVN84l5) independently asks for a controlled comparison. The control survives even if the entire first review is set aside. An accidental paste and automated generation are both possible.

### When a chair reports AI assistance

In [the mobility paper](readings/batch-039/h67v30Z5SL.md), the [chair](https://openreview.net/forum?id=h67v30Z5SL&noteId=FpfvPnfCO4) reports that reviewers used AI tools and describes a personal reread. There is no individual account of what was delegated. Treat the forum as disputed in the strict review count. Then ask what you can establish without any reviewer's authority.

[GmoT](https://openreview.net/forum?id=h67v30Z5SL&noteId=5sjf6ZDO11) asks whether predicting familiar locations can score well even when the model ignores the person's history. The [authors](https://openreview.net/forum?id=h67v30Z5SL&noteId=owLB4QwM6p) report that **all seven future days** already appeared as training targets for that same user in 99.4–99.9% of main-split test windows. That setting can test retrieval within a period. It offers little evidence of future prediction. In the [new forecasting comparison](https://openreview.net/forum?id=h67v30Z5SL&noteId=sHU0SE0wvB), repeating last week beats every learned model on the composite score on all four datasets. By construction it has zero chance of predicting a location absent from that week.

A second point survives even if we ignore the objection entirely. The authors withdraw their original 48–99% attribution to the compression change. Their [factorial comparison](https://openreview.net/forum?id=h67v30Z5SL&noteId=cCUdJQVm5m) holds the representation fixed and changes the prediction head and objective. For New York, the gain in recall from supplying the correct history instead of another person's, on future places absent from the prefix, goes from .042 to .562 within the period. In forecasting it goes from .000 to .030. The head matters in these tests. The size of its effect depends heavily on which history the model could have memorized. These are reported results from the reply, without an independent rerun.

**Use the review as a source of test designs. Use the resulting control as evidence.** Even a flawless authorship detector could not tell us how much the metric paid for copying.

### When the suspicion points in the other direction

In [the uncertainty benchmark](readings/batch-038/d8YA40OtHW.md), [NiXR](https://openreview.net/forum?id=d8YA40OtHW&noteId=aT4W2nJU7h) suspects a particular model helped write an **author reply**, allowing for translation. The [authors](https://openreview.net/forum?id=d8YA40OtHW&noteId=nMudCcU9UL) report using a different tool for polishing previous replies. This supplies no evidence about who wrote the review. It also illustrates why guessing a tool from a sentence is unreliable.

We give [NiXR](https://openreview.net/forum?id=d8YA40OtHW&noteId=b9fAd17vCP) 80% for human-led reasoning, with two concrete reasons. The reviewer proposes changing factual correctness while holding expressions of confidence fixed, then [acknowledges an incorrect assumption](https://openreview.net/forum?id=d8YA40OtHW&noteId=Xfkv5JAiFj) about access to answer logits. A confidence score for the selected answer and a correctness indicator can suffice for calibration error. For an incorrect answer in a multiway task, neither tells us the probability assigned to the correct choice.

The [authors' test](https://openreview.net/forum?id=d8YA40OtHW&noteId=5ytxzFw4Jr) on 30 matched sets finds a 31.46-point shift with different wording at fixed content. At fixed wording of uncertainty, factual truth alone shifts the judge by 8.27 points on a 100-point scale, with a paired 95% interval of 3.61 to 13.45. The judge can pick up correctness as well as expressed confidence. The test leaves open how much that explains on the benchmark. The [chair's account](https://openreview.net/forum?id=d8YA40OtHW&noteId=ynVLXixeMI) mentions a later negative preference that the visible favorable follow-up does not document. Keep the two records separate. A valuable test can survive even when the final vote is uncertain.

### An earlier-year check on two disputed citations

In the [2026 TAH-QUANT exchange](readings/batch-048/cEkVJeMwSd.md), [7EhT](https://openreview.net/forum?id=cEkVJeMwSd&noteId=LTrKNRLAka) asks why two recent alternatives are missing. Both the [authors](https://openreview.net/forum?id=cEkVJeMwSd&noteId=t8ZkJasv0G) and [chair](https://openreview.net/forum?id=cEkVJeMwSd&noteId=ljavLlH5Bz) report difficulty locating them. Independent checks of the [NeurIPS 2023 index](https://papers.neurips.cc/paper_files/paper/2023) for LightQuant and the [ICML 2024 index](https://proceedings.mlr.press/v235/) for PipeQuant also produced no title matches, including hyphenated spellings. A nickname or mistaken year remains possible. Set the comparison aside pending an identifiable paper. The authors' report of a detector score does not authenticate anyone.

The very same reviewer asks what happens if the expensive transform runs on backward gradients. The [reply](https://openreview.net/forum?id=cEkVJeMwSd&noteId=y3H84tEhJk) reports losses of 2.520 and 6.039 after 600 steps for the two four-bit configurations. The summary also mentions gradient scaling. The useful next test holds scaling fixed, compares with the deployed six-bit path and measures how much communication stays on the critical path. This test remains worthwhile even at our 40% human-led guess.

An independent [reviewer](https://openreview.net/forum?id=cEkVJeMwSd&noteId=fLvRSNMGOE) obtains a [throughput sweep](https://openreview.net/forum?id=cEkVJeMwSd&noteId=iMMjZx25HQ) whose fastest configuration gives a smaller speedup ratio. At 500 Mbps, 4,289 tokens per second at 1.78× beats 4,016 at 2.35×. That result survives exclusion of the disputed review altogether.

### A reviewer who disclaims AI generation can still miss an equation

[h3ER](https://openreview.net/forum?id=RSvBc8XlqY&noteId=YTYamReVDZ) explicitly denies generating reviews with AI and [returns to the theory after rebuttal](https://openreview.net/forum?id=RSvBc8XlqY&noteId=vq19GYqbJp). We assign 80% human-led and **mixed** for substance. The [chair](https://openreview.net/forum?id=RSvBc8XlqY&noteId=hiHYVk1Bzr) credits this review and repeats a striking criticism that the authors never constructed a Hamiltonian. Open [Appendix A, Eq. 21](https://openreview.net/pdf?id=RSvBc8XlqY#page=16). It gives an explicit construction. The [sampling procedure](https://openreview.net/pdf?id=RSvBc8XlqY#page=20) works with the induced image dynamics and never evaluates the Hamiltonian itself. Those facts are compatible.

The [stronger criticism](readings/batch-036/RSvBc8XlqY.md) survives. Every admissible smooth path can be given such a realization. What prediction changes because the authors have chosen this representation? [Another reviewer](https://openreview.net/forum?id=RSvBc8XlqY&noteId=bUq0gAfXdJ) asks for two much simpler video updates using the same backbone. The [reply](https://openreview.net/forum?id=RSvBc8XlqY&noteId=Ycj4ktUqqK) offers an image experiment. That leaves the primary video claim unresolved. Confidence about who made a point and evidence that the point is correct can pull in opposite directions.

### Two identical disclosures, two different decisions about evidence

Two 2027 comparison cases help interpret the rejected papers. [3RCm](https://openreview.net/forum?id=VseZJ6MGKd&noteId=lYfMTSp6oz) and [bfhs](https://openreview.net/forum?id=ax56hvx2w2&noteId=SWUUsWK6Jm) use identical wording to describe AI help with analysis and polishing while claiming personal formulation of their concerns. That tells us more about process than most reports. It identifies neither the origin of each question nor any connection between the two signatures.

- In [CM-QAT](readings/batch-021/VseZJ6MGKd.md), 3RCm asks which semantic groups were missing when the teacher's feature partition was constructed. The [reply](https://openreview.net/forum?id=VseZJ6MGKd&noteId=FbbyQQxhMs) removes about 90% of teacher-predicted cats and dogs **from the partition-building sample only**, replacing them with other groups while leaving training pairs fixed. FID moves from 24.51 to 24.94. Average displacement grows more for the underrepresented groups, but the differential varies across seeds. This separates how the metric partitions space from how the student is trained. Dropping this 60% substantive review loses a distinctive question. Keep the experiment with its limitations. [3dBq](https://openreview.net/forum?id=VseZJ6MGKd&noteId=qkmJUHrXhI) still challenges what was matched at initialization.
- In [Subdivision Measure Matching](readings/batch-084/ax56hvx2w2.md), the request for sampling costs survives even if bfhs, rated 50% mixed here, is removed. [J2MM](https://openreview.net/forum?id=ax56hvx2w2&noteId=uQJ4uTh0kt) counts 2,048 sequential draws and asks for elapsed time. The [reply](https://openreview.net/forum?id=ax56hvx2w2&noteId=SkNz8eWOsw) gives a large arithmetic savings with caching. Serial dependence leaves latency an open question. The same numbers in two answers count as one comparison.

The first paper was accepted. The second has no archived decision. Neither belongs in a count of rejections.

### Did the disputed review supply the only reason to run the test?

In [latent communication](readings/batch-036/UCSm45sWOk.md) the [chair](https://openreview.net/forum?id=UCSm45sWOk&noteId=a81DKg2lSS) downweights [vfgt](https://openreview.net/forum?id=UCSm45sWOk&noteId=UhWGFz0yUn) after a system flag. We rate that report 50% and substantive. List the three requests separately before removing it.

| Requested evidence | Surviving source | What we learned |
|---|---|---|
| Locate the network crossover | [QcHa](https://openreview.net/forum?id=UCSm45sWOk&noteId=J5Kc2vxtRY) explicitly asks for slower links | In the [short-window test](https://openreview.net/forum?id=UCSm45sWOk&noteId=BIjBCl3G34), checkpoints cost 8.36 extra ms at 50 Mbps and save 4.39 ms at 75 Mbps. The long-window threshold was only projected. |
| Compare quality, bytes and computation together | [y8Qw](https://openreview.net/forum?id=UCSm45sWOk&noteId=FGiXQDERNe) requests the joint curve and QcHa specifies the ratio | At [matched recomputation](https://openreview.net/forum?id=UCSm45sWOk&noteId=0kefNhawhk) the quality differences from CacheBlend narrow to within 1.5 points. The time and byte differences remain large. |
| Remove only the reader's document features under the 96-byte address limit | QcHa challenges the novelty of query expansion. Only vfgt spells out this ablation. | The [authors](https://openreview.net/forum?id=UCSm45sWOk&noteId=9DDFdgJPAt) report 179 versus 310 hits in 400 questions. The same table appears in another branch. Keep one result and drop any claim of independent demand for this precise test. |

There is another reason to check the prompt. A [different experiment](https://openreview.net/forum?id=UCSm45sWOk&noteId=BIjBCl3G34) changes how the distractors were chosen. When they also resemble the reader's evidence, the gap narrows to 110 versus 123 hits. The information is valuable to the extent that it distinguishes the target from the alternatives likely to survive the first stage.

### What does a denial add?

In [SSTQ](readings/batch-036/W8MNmj29ws.md), [8BLf](https://openreview.net/forum?id=W8MNmj29ws&noteId=XXGxZliSdO) disclaims AI use, names a relevant alternative and includes minor presentation requests. The submission already gives the packet length. [nG6R](https://openreview.net/forum?id=W8MNmj29ws&noteId=duqUYavKZA) has no comparable process declaration but substitutes a cheaper setting into that very formula and traces a missing weight between two equations. We assign both 80%, with mixed and substantive value respectively. The [reply](https://openreview.net/forum?id=W8MNmj29ws&noteId=wIrI4eADR9) confirms the cheaper setting makes two methods coincide. A declaration can affect our judgment of origin without adding any weight to a scientific argument.

[ProtoFlow](readings/batch-066/bXrCVJ6zzg.md) supplies an accepted comparison. [5xQh](https://openreview.net/forum?id=bXrCVJ6zzg&noteId=7ne8PpqK6J) denies tool use and asks about feeding continuous vectors to a decoder trained on discrete codes. Keep the exact same generated vectors and decode each with and without reassignment to its nearest code. This single change tests whether quality depends on leaving the training representation. The other reports still question the theory. They do not replace this specific test.

### When we cannot assign a warning

- In [EvoWorld](readings/batch-062/4D9gkWAVWM.md), the chair reports that one of two flagged reviewers denied use and the other revised a disclosure. We cannot tell which. Removing both still leaves a test of continuous prediction that scores a piecewise interpolator exactly at its knots. Ask for times between knots before claiming an interpolation advantage.
- In [the retrieval paper](readings/batch-064/Rl0Ur3UcoU.md), the chair raises a concern about overlapping reviews. The strongest control is already in the paper. At the same rounded mean residual, moving error into the worst patches increases pair reversals from 10.5% to 15%. Check the error distribution at fixed rate even if every review disappears.
- In [the edge study](readings/batch-022/b6NjjIgfsT.md), the chair mentions an unnamed reminder. All three reports challenge the missing control for synthetic generation. Even without them, closing 80.6% of a reference-score gap is compatible with learning none of the teacher's distinctive errors. Test agreement where the teacher differs from the reference.
- In [the output-head study](readings/batch-023/ylk9tGGim0.md), two unidentified notices leave the individual attribution open. An [author reply](https://openreview.net/forum?id=ylk9tGGim0&noteId=rjvLFgq43G) puts a 73% head-weight saving against INT8 beside 6.5% for the graph and shared embeddings against the practical four-bit alternative. Both the scope and the baseline change. Recompute 1 − 811.57/868.19 before crediting the deployment gain.
- In the earlier [PersonalQ](readings/batch-086/03MfCNn3pF.md) comparison, [cBSy](https://openreview.net/forum?id=03MfCNn3pF&noteId=P8eaiMc2Y0) reports grammar and clarity assistance with independent reasoning. The separate formatting accusation remains unverified. Two other reviewers supply reasons to measure realized device cost. This record lacks a decision.

## What a pasted interface warning establishes

The [Gy5v report on ObjexMT](https://openreview.net/forum?id=pKKtSi88fH&noteId=0NCAitZomJ) ends its summary with Korean interface text offering a retry and warning that Claude can make mistakes. This is unusually direct evidence of text passing through an assistant interface. Translation, editing, summarization and generating the evaluation would all be consistent with that trace. We give the intellectual work **40% · mixed**. Our uncertainty about who chose the objections is much greater than our uncertainty about the presence of interface text. This example is from the **2026** cycle.

Three checks lead to three different decisions.

1. **Keep the validation question.** The [paper](readings/batch-051/pKKtSi88fH.md) fits a similarity threshold on 300 examples and reports agreement there. Split by source and hold out examples when reporting the selected threshold's F1. Do not confuse the selection bias in agreement with the performance table on 2,817 conversations.
2. **Correct the proposed calculation.** For a binary event, partition forecasts by the exact probability issued. The mean squared error equals outcome variance minus the variance of group outcome frequencies plus the mean squared gap between forecast and group frequency. The review reverses the signs on the first two terms. For a constant forecast of 0.5 and balanced outcomes, the actual score is 0.25. The suggested signs give −0.25. That one-line check is enough to reject the formula.
3. **Discard the report entirely and look again.** [Lrie](https://openreview.net/forum?id=pKKtSi88fH&noteId=tGx5ilJdtP) still questions reliance on one judge. Independently, the claimed equal-mass length bins in [Table 8](https://openreview.net/pdf?id=pKKtSi88fH#page=15) imply a mean of at least about (0 + 1,500 + 2,500 + 4,000)/4 = 2,000 characters. [Appendix B](https://openreview.net/pdf?id=pKKtSi88fH#page=14) says 828. Check population, units and bin counts before treating a length trend as advice about deployment.

## What happens when we follow the references?

We scanned all 6,862 official reports for modern arXiv-shaped numbers, including reports awaiting a full reading. The [occurrence index](readings/references.tsv) links each report and target. The [title table](readings/arxiv-titles.tsv) records the source of each title, 513 from cached arXiv Daily metadata and 321 from arXiv lookups. The [script](readings/references.py) measures text matches only. A repeated identifier in a citation and its URL counts twice. A number outside this format, a name without an identifier or a citation in a follow-up falls outside the screen.

| Reports screened | Occurrences | Distinct IDs | Reports with IDs | Papers with IDs |
|---|---:|---:|---:|---:|
| All years and outcomes | 1,145 | 834 | 567 | 484 |
| Rejections | 514 | 410 | 259 | 227 |
| 2027 rejections | 250 | 208 | 117 | 108 |

Of those 250, 122 have the normalized title nearby and 36 elsewhere in the report. Three more match over three quarters of the indexed title words locally after common words are removed. Another 57 use a direct link. The remaining 32 require inspection. **These are search categories.** Titles change between versions. Some authors cite methods by acronym. A correct title can appear next to the wrong claim. This screen does not measure a citation error rate.

- In [the 2027 speech paper](readings/batch-016/znwlEJDy1v.md), [8cuu](https://openreview.net/forum?id=znwlEJDy1v&noteId=yASKVZLarI), **60% · substantive**, describes an earlier fully quantized eight-bit speech transformer. The wording differs from the [indexed title](https://arxiv.org/abs/1911.03604), but its abstract supports the characterization. Credit the precedent. It still takes a separate argument to establish that the earlier system makes the same choice about operator boundaries.
- In [CompSRT](readings/batch-048/ZmOmEJn5MM.md), [9peg](https://openreview.net/forum?id=ZmOmEJn5MM&noteId=Gaio1aUMGH), **50% · mixed**, identifies a real alternative, [MambaIRv2](https://arxiv.org/abs/2411.15269), with an identifier for [a neutron-star study](https://arxiv.org/abs/2501.01234). The first authors listed for two other references also disagree with the primary records. Discard the bibliographic details. Keep [the experiment this request elicited](https://openreview.net/forum?id=ZmOmEJn5MM&noteId=yn0cWKCxa9). An error this conspicuous still tells us little about who suggested the experiment.

When an objection turns on prior work, check the identifier, the particular claim, the version available at review time and the conditions needed for the proposed comparison. Each step can change a novelty judgment.

## When two reports use the same words

We compared the four prose fields of all **6,862 official reviews**, including the ones still awaiting full reading. The [passage index](readings/overlap.tsv) records every pair with a run of at least 30 identical tokens within a field after lowercasing and splitting punctuation, retaining apostrophes and hyphens. [The script](readings/overlap.py) verifies actual token equality and separately tests whole fields for character equality. Its categories describe the shared passage after inspection. The threshold is a way of finding things to read. It has no validated relation to machine authorship. The screen misses paraphrases, shorter repetitions and any source outside this archive.

| What recurred | Distinct review pairs | How to count it |
|---|---:|---|
| Bibliographic entries | 12 | No bearing on independence of the argument |
| Review form instructions | 3 | One template can produce many pairs |
| Generic assessments or background | 6 | Read the application to each paper |
| Benchmark or comparison requests | 3 | Count the shared wording once when assessing independent demand |
| Process disclosure | 1 | Read each declaration in context |
| Entire paper summary | 1 | Assess the criticism and subsequent responses separately |
| All four prose fields | 1 | Establish which submission the text describes |

The **27 pairs** are neither 27 independent events nor 27 cases of AI use. Three reviews sharing form instructions alone produce three pairs. Twelve pairs share bibliographic material. The [source table](readings/provenance.md) records the two full-field cases alongside declarations and concerns, and the strict exclusion sets aside both sides of each full-field match.

### A shared summary, different reasoning

In [VQ-LLMTS](readings/batch-040/lqqXe3gsxg.md), [dfgS](https://openreview.net/forum?id=lqqXe3gsxg&noteId=rRx7pdy6SG) and [JCz5](https://openreview.net/forum?id=lqqXe3gsxg&noteId=QZKbv7sQr0) have identical 722-character summaries. Their criticisms differ. JCz5 asks for a continuous representation and a single codebook as controls. In a [follow-up](https://openreview.net/forum?id=lqqXe3gsxg&noteId=5Aiy8GFL86), dfgS points out that reconstruction figures do not answer whether the second codebook improves forecasts. We rate JCz5 at 50% and dfgS at 70%, both substantive. The repeated text cannot settle who selected either test.

Remove both. [LgVB](https://openreview.net/forum?id=lqqXe3gsxg&noteId=aalNw9ELSk) still identifies the missing single-codebook control. More usefully, this reviewer specifies a feasible replacement for text generated from the **actual future**. Run a forecaster on history, describe its predictions using the same rules, then compare with that forecaster alone. The [M4 answer](https://openreview.net/forum?id=lqqXe3gsxg&noteId=iDBsKQVeZp) improves an error score from 0.8685 to 0.8485 against using no future text. [The other datasets](https://openreview.net/forum?id=lqqXe3gsxg&noteId=1YcFuTtXo1) show improvements on both errors in only two of eight cases. This is a testable research constraint even if the repeated summaries contribute nothing.

### An entire report filed twice

[FGw6 on QuantaSpike](https://openreview.net/forum?id=RhoXdIJKzZ&noteId=EKWeRYnb0m) and [VmUZ on ACT-SNN](https://openreview.net/forum?id=TlO7NHkqAg&noteId=VDSttlUyYb) have identical summary, strengths, weaknesses and questions, totaling 1,931 characters. The numerical ratings are 1 and 3. Use the named neuron, transformation and question about eight relaxation steps to place the argument. It describes [ACT-SNN](readings/batch-065/TlO7NHkqAg.md). The [reply](https://openreview.net/forum?id=TlO7NHkqAg&noteId=6rOrIdxjbd) reports that complete silence required 68 relaxation steps in one run. The [QuantaSpike reading](readings/batch-028/RhoXdIJKzZ.md) identifies different timing and a different mechanism. Exclude the misplaced report from substantive evidence about QuantaSpike. We cannot recover the cause of the duplication, the intended rating, or the identities of the writers.

### A request repeated three times

In two 2026 reports the same passage asks for harder reasoning and coding benchmarks. It occurs once in [KBVQ-MoE](https://openreview.net/forum?id=veFs5UfYq9&noteId=KcKVjHebNl) and twice, as objections 1 and 3, in [BiMoE](https://openreview.net/forum?id=GdnlENuK0D&noteId=uFCxJpX35j). A phrase count gives three, a report count gives two, and a conservative count gives one formulation. The number of independently formed judgments is unknown. Only the last question matters for a claim about reviewer taste.

### A mistake can reveal more engagement than a correct summary

In the 2026 [Panorama exchange](readings/batch-044/D60hnNQl0Z.md), [6PQd](https://openreview.net/forum?id=D60hnNQl0Z&noteId=XSpet7H0AL) finds an implausibly cheap operation. The authors identify [a factor of 100](https://openreview.net/forum?id=D60hnNQl0Z&noteId=1uhfRBtJ3f). In the same exchange the reviewer [acknowledges a mistake](https://openreview.net/forum?id=D60hnNQl0Z&noteId=jMqJsQ030t) after the authors explain how a bound works on a specific pair of vectors. It is the sequence of checking, correcting and retaining a distinct open question that supports the 80% estimate.

### Two zero scores with very different follow-ups

In [HEX](readings/batch-048/YtBJHVbxf8.md), [xdPS](https://openreview.net/forum?id=YtBJHVbxf8&noteId=0Z3ist2oMI) identifies a layout problem. The authors [fix the tables](https://openreview.net/forum?id=YtBJHVbxf8&noteId=PTitnlag0l). No archived technical reassessment follows. We record 50%, superficial. A real defect can consume a whole review without telling us anything useful about the research idea.

In [LOTION](readings/batch-049/gpeXJ9UI07.md), [hfWb](https://openreview.net/forum?id=gpeXJ9UI07&noteId=X0J1aQfGl6) gives essentially no scientific reasons. The reviewer then [apologizes and rereads](https://openreview.net/forum?id=gpeXJ9UI07&noteId=FGEWhnQGg1) and [asks a specific question](https://openreview.net/forum?id=gpeXJ9UI07&noteId=Ohe1URnLGb) about separating a training penalty from the rounding rule. The [chair](https://openreview.net/forum?id=gpeXJ9UI07&noteId=cIw5Gab8D8) disregards the zero and considers the later comments. We record 70% for engagement across the thread and *superficial* for the original report. A filter on original scores misses a useful test. A filter on detailed later replies risks crediting the committee with evidence it lacked when scores were first assigned.

For a study of initial taste, freeze the original reports before reading replies. For a study of how research improves, retain the sequence and identify the first person to propose each test. Neither zero establishes who drafted the text.

## When the chair repeats a review

A review, the authors' restatement of it, and the chair's explanation of why it mattered can all express one idea. To study **independent demand**, count the initial source once. To study **influence on a decision**, the chair's attention to it is additional evidence. To study **truth**, check the manuscript and the last reply.

The [chair comparison](readings/chair_overlap.py) searches the same four review fields against every textual field of the corresponding chair report. It uses the 30-token rule above and records the longest run for each [matching field pair](readings/chair-overlap.tsv). Of 1,573 archived chair reports, 29 share a passage with an official review and 13 share one outside the reviewer's summary. For rejections the corresponding counts are 14 and 7 of 1,008. For 2027 rejections they are 6 and 3 of 610. Quoting a reviewer is a normal part of explaining a decision. These are lower bounds on textual reuse under this rule. Absence of a match offers no evidence of independent reasoning.

Inspect all three 2027 rejection cases with a match outside the reviewer summary.

- **A warning follows the quotation.** [The chair on PROTOQUANT](https://openreview.net/forum?id=qUpUiOSDpP&noteId=GN5Bj8ftck) explicitly quotes [unJ7](https://openreview.net/forum?id=qUpUiOSDpP&noteId=ilmzUM7RDe) about extrapolating one layer to the full model, then records a translation disclosure after a flag. Dropping the review while retaining its quotation as a fresh endorsement defeats the exclusion. [EW6A](https://openreview.net/forum?id=qUpUiOSDpP&noteId=LxgpukQXJH) independently asks for a stronger comparator. The [manuscript check](readings/batch-014/qUpUiOSDpP.md) establishes how little full-model agreement was actually measured.
- **A correct argument travels alongside an incorrect inventory.** In [OPQ](readings/batch-001/91Q3RaHTYz.md), [oGLi](https://openreview.net/forum?id=91Q3RaHTYz&noteId=2sG6KK0wBi) shows why a fixed positive mixture would also supply the corrective gradient. [The chair](https://openreview.net/forum?id=91Q3RaHTYz&noteId=HLEkVCMexR) carries the argument forward but also lists BitDistiller among missing comparisons. The paper includes an adaptation, and the [additional comparison](https://openreview.net/forum?id=91Q3RaHTYz&noteId=IMujrkYphn) puts the adaptive rule just 0.24 points above equal mixing with the representation term held fixed. Ask whether that difference reproduces.
- **An absent test became an adverse result.** In [Let Attention Flow](readings/batch-041/rbuqRwx9F0.md), the [chair](https://openreview.net/forum?id=rbuqRwx9F0&noteId=2aQV9uM0gi) repeats [tUDW's concern](https://openreview.net/forum?id=rbuqRwx9F0&noteId=KPDRfgMKwR) about the object being updated and separately calls for a missing energy measurement. The [authors had supplied a limited measurement](https://openreview.net/forum?id=rbuqRwx9F0&noteId=ChgMuYh5ps). In that experiment image quality improved as the measured energy increased. [8FxW's reply](https://openreview.net/forum?id=rbuqRwx9F0&noteId=XDpvx1BzYi) identifies the contradiction. Teaching this as a request for more ablations would lose the main scientific result.

A shorter match can be equally important. In [NashQuant](readings/batch-052/rROO0zuvCY.md), the [chair's entire summary field](https://openreview.net/forum?id=rROO0zuvCY&noteId=JmRzF8n0Ya) reproduces [dzaY's 97-token summary](https://openreview.net/forum?id=rROO0zuvCY&noteId=745S8XWXpk) after normalization. The chair's concerns field also repeats short phrases from [Tfoj](https://openreview.net/forum?id=rROO0zuvCY&noteId=9Kj3zytKy1) that fall below the search threshold. Preserve the distinction between an independent objection, a quotation and a decision that cites it.

### Was the reviewer looking at an earlier version?

Try scoring [JNRk's RGVQ review](https://openreview.net/forum?id=y6yrEPkSKM&noteId=N3M6fBjr59) from the archived PDF alone. It asks for GFT with EMA or reset, GQT with SimVQ and training pseudocode. A search finds **all four**. It would be easy to infer that someone generated questions without reading. Now open [the revision log](https://openreview.net/forum?id=y6yrEPkSKM&noteId=gwgGkIT4Pr). The authors credit JNRk with prompting those additions. A second reviewer caught an expectation that went missing in the proof. The archived version includes that too.

When a demand looks trivial, preserve the version the reviewer could have seen. Search the replies for additions, errata, moved figures and changes in notation. Without that history, an apparent miss stays unresolved. In a successful review the strongest evidence of careful reading may already have disappeared from the paper. [Full reading and remaining mathematical issues](readings/batch-052/y6yrEPkSKM.md)

## Should we trust earlier years more?

The concern worth testing is that a recent report may list minor defects without doing the intellectual work of a review. An observable consequence would be fewer reports identifying even **one consequential issue**. In this inventory, 1,654 of 1,901 reports on 2027 rejections clear that bar, versus 1,106 of 1,565 on the three previous cycles combined. That goes against a blanket discount for the new year. A long report with one useful challenge and ten spurious demands still clears the bar. The [four-year tables](readings/reviewers.md#do-this-years-reviewers-raise-less-useful-objections) measure neither the fraction of trivial requests nor the frequency of AI use.

**The estimates favor reviewers who leave more evidence.** In 322 rejected 2027 papers, some reviewers left a signed comment after reviewing and others had no visible comment. Within each paper, calculate the share with a substantive contribution in each group, then average the differences. The gap is 5.2 percentage points in favor of those who commented. Require a 70% human-led guess and set aside documented concerns and assistance and it grows to 23.4 points. The manuscript is the same. The opportunities to observe the reviewer thinking are different.

A reviewer who spots a decisive counterexample in the first round may have nothing left to say. Someone who returns merely to thank the authors contributes little new evidence. The useful event is a **specific update**. Can you tell what the reviewer initially believed, what fact they learned, and which part of their assessment changed? When no update is visible, check the first-round inference directly. The gap above is a warning against treating a low estimate as evidence of misconduct. Variation in audience, paper mix, accessible discussion and how readers applied the rubric also limits year-to-year comparisons.

### Why so few estimates below 50%?

Only two reports among the 1,901 on 2027 rejections have a human-led estimate below 50%. Another 103 sit at 50% and 659 at 60%. The [distribution by year](readings/reviewers.md#where-did-the-human-led-estimates-land) exposes the asymmetry. We often see something that looks like situated judgment. We rarely see who prepared a review. A capable system could generate a detailed control. A human can miss an appendix, demand a trivial edit or paste a paragraph from the wrong window. A low count of adverse guesses supplies **no upper bound on assistance**.

- In [TraceGate](readings/batch-031/7zDzdnMh1m.md), Tf7U goes from a relevant summary to objections about gradient SVD and SEA-LoRA. The chair sets the misplaced criticisms aside. Little remains to use from that part of the report.
- In [the ultrasound study](readings/batch-035/Qn7QNDbK1o.md), gxip switches to patient graphs and gene prediction. Remove both questions. The earlier request for a tokenizer comparison is relevant and the authors supply it. A contaminated report can still point to a valid experiment.

Both receive 40%. The exact difference between 40 and 50 is weakly grounded. Moving both to 50 would change none of the strict-filter conclusions. Claims about the identity of a writer should carry much less weight than the decision to discard an irrelevant objection.

Earlier reports deserve the same check. The [2025 vision review](readings/batch-055/GraOHDxFjl.md) treats future work as an experiment already performed. A [2026 video review](readings/batch-051/nfOnCngWtp.md) praises two sweeps absent from the archived text. Unsupported praise can be especially costly. It can persuade us to skip the very control a new idea still needs.

## How widely does the stricter evidence extend?

For the 345 catalog rejections, the [review index](readings/reviewers.md) counts 644 substantive reviews at or above 70%. Removing documented concerns and assistance leaves 642 across 335 papers. Only 231 have two or more such reviews. The difference matters when inferring taste. A single report can suggest a decisive test. With two eligible reports we can start checking whether they independently identified the same missing fact. We still have to check their actual questions and when each appeared.

These numbers reflect our rubric and which exchanges are visible. The strongest technical checks contribute to both judgments, so the filters are correlated. To learn whether the newest reviews contain more trivial objections than earlier ones, code objections individually, hide the year and decision, match on topic and reply availability, and compare both years under the same rubric. The coverage and subject mix so far do not warrant a trend claim.

For **all 610 rejections** in the 2027 inventory, 1,901 reviews contain 1,654 rated substantive, 235 mixed and 12 other. At 70% with the documented exclusions, 1,113 remain across 588 papers. Two or more qualify on 405 papers. At 80% just 179 reports remain across 161 papers. The exact number depends strongly on how willing we are to infer human involvement from behavior. A high standard for attributing an intuition should not erase a checkable result.

[All 22 papers the 70% filter would hide](readings/exclusions.md) get a second pass without relying on reviewer authority. Twelve disappear solely because of confidence estimates. Five lose the only qualifying sources when we add the documented exclusions, two others have documented concerns covering all their substantive reviews, and three have no fully substantive report. Some of the best exercises in experimental design survive in this group.

Across all four years, 1,878 of 3,466 reports clear the stricter bar. That leaves at least one on **966 of 1,008 papers** and at least two on 669. The [20 earlier papers left out](readings/exclusions-early.md) complete the exercise. Eighteen have a substantive review below the threshold. One has only mixed reports and one received only procedural objections. You can still test an energy claim by reconstructing average watts or refute a claim of uniform dominance by checking one endpoint.

## How to use this when choosing research

1. **Cover the estimate.** Reconstruct the objection and the smallest observation that would resolve it. Check the actual paper, including its appendix and subsequent corrections.
2. **Uncover the estimate.** If the lesson is about expert taste or community demand, ask whether there is independent support from another review or another paper. Repeated generic requests or multiple references to the same note make weak evidence of a common belief.
3. **Drop uncertain sources.** Try retaining only reviews rated substantive and at least 70%, then separately exclude disputed provenance. If the lesson survives through a reproduced calculation or an author experiment, keep it as an empirical lesson. If a belief claim vanishes, keep it as a hypothesis. This sensitivity check is deliberately conservative and can discard good reviews.
4. **Do not make accusations.** These annotations guide reading and experimental priorities. They cannot establish policy violations, dishonesty, intent or the proportion of machine-written reviews in a conference.

## What the stricter filter throws away

The [quotation counts](readings/reviewers.md) show how often an excerpt survives. The [contrarian chapter](contrarian.md) applies the filter question by question. For the other two chapters, these are the concrete consequences of omitting the less certain sources.

- In [expert intuitions](intuition.md), the team-communication praise and the training-alarm prompt fall below the threshold. One can still subtract the effects of helpful and mismatched messages. That comparison measures a loss of discrimination. A warning on a run that ended before divergence gives no direct estimate of time saved. Neither inference needs a reviewer to endorse it.
- In [cheap tests](kill-tests.md), the QUASAR and TempoQuant prompts disappear. The authors' factorial results and the rotation-only result still identify the contribution of a familiar component. The BitNest reply still reports which verification shape restored agreement. The complexity penalty still reverses the intended order for two negative gains. These tests stand on their observations and arithmetic.
- The two-pass calibration question also drops out. Here the size of a reversal is close to the reported run variation, and the published examples complicate the authors' bound. Keep the request for paired repeats. Do not teach that iterative fitting is unstable from this exchange alone.

This is why a book about reviewers should keep a record of what the authors actually supplied. A weakly sourced question can elicit excellent evidence. A strongly engaged reviewer can also make a mistake.

## Recording a judgment

Use one row per official review in the paper record under `## Reviewer evidence`. Put the discussion link on the reviewer name. Use plain integer percentages, one value label and a specific reason. Acknowledge conflicting or incomplete evidence. For example, an original technical check without a reply can warrant 70 or 60 depending on how independently it tests the paper. When there is no reliable signal use 50. A reply by the same reviewer informs that one assessment, never an additional vote. Quote labels refer to that reviewer in that submission, including when the excerpt is a follow-up.

After updating the [reading ledger](readings/ledger.py) and chapter index, run `python -B reviews/readings/judgment.py --refresh` from the textbook directory. This checks the IDs, adds links beside quotations and rebuilds the index. It does not infer scores.
