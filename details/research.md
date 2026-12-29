# Reading reviews to choose better research questions

[Six questions](../core/research.md) · [Survey results](../reviews/screen.md) · [Find a paper](../papers/research.md) · [Note-level index](../reviews/notes.tsv)

A broad sweep has a specific advantage. It lets you recognize the same reasoning error across unrelated projects, find reviewers who predicted its consequences and see what happened when somebody tried their suggested control. Keep the **argument** as the unit of study. Several independent arguments can appear in one review, and a low rating can accompany a valuable discovery.

## Three ways into the material

| If you have… | Read in this order | Finish with |
|---|---|---|
| An afternoon to pick a problem | [Research taste](../reviews/taste.md), [recurring questions](../reviews/demand.md), [contrarian questions](../reviews/contrarian.md) | A prediction on which two plausible explanations disagree |
| A result and a large run under consideration | [Expert intuitions](../reviews/intuition.md), [cheap tests](../reviews/kill-tests.md) | A matched alternative and a condition for stopping |
| A paper with several competing claims | [Contribution standards](../reviews/contributions.md), [research taste](../reviews/taste.md) | One central claim that survives a skeptic's strongest alternative |

## A worked synthesis across unrelated papers

Suppose a group wants to allocate a limited precision budget using a new sensitivity score. The proposal can fail even if the authors correctly identify important components, correctly estimate each individual improvement, and achieve high overall rank correlation. Here is how to discover that cheaply.

1. **Does the factor affect the decision?** The [DAMP reviewer](https://openreview.net/forum?id=uo5OpAXPn0&noteId=wN9Gakllti) and the [BMoEQ reviewer](https://openreview.net/forum?id=c3FJN8d9Wz&noteId=j2wCPzDA0F) raise related issues. A common positive multiplier applied to final scores within a group preserves order. Under a fixed quota it changes no choices. Under a threshold it can change how many items qualify. [DAMP itself weights errors before averaging](../reviews/readings/d/uo5OpAXPn0.md), allowing a temporal effect even with fixed quotas. Log these differences separately.
2. **Is the score measuring the change we can make?** From [Owen-MoE](https://openreview.net/forum?id=Hyo9CqELcu&noteId=psqTquf8qO), deletion and a two-bit upgrade are different interventions. For two scalar outputs of 10 and 0.4 represented at low precision by 10 and 0, deletion selects the first for protection. Only the second can improve by restoring precision.
3. **Will chosen edits work together?** In [Contextual Utility](https://openreview.net/forum?id=W7ENwItdpD&noteId=CMlxWDDHA1), a reviewer suspected that the selected edits repeatedly correct the same residual. For a residual of 1, edits of 0.9 and 0.85 reduce squared error individually. Adding their gains predicts a physically impossible negative loss. Applying both yields 0.5625. Pairing 0.9 with a much weaker 0.1 gives zero.
4. **How much does the final mistake cost?** A [Compress Locally reviewer](https://openreview.net/forum?id=34VlQmtqkM&noteId=Op6yJ0iP92) asked for selection regret. Construct 20 alternatives with true scores 100, 70, 18, 17, …, 1. Swap the top two predictions. Spearman correlation is about 0.9985, yet the decision loses 30 points. Equally, many rank errors near a genuine tie can cost almost nothing.

Run `python checks/research.py` for these constructed examples. Together they suggest an inexpensive sequence. Compare the actual selected indices, measure realistic substitutions near the cutoff, replay the selected set, then measure loss relative to the best tested alternative on fresh data. Identical choices by construction rule out a gain through selection alone. A tie on a small sample can miss rare switches.

## A second worked synthesis · Which result would change your decision?

Imagine you have built a correction that passes its unit tests, improves reconstruction on fresh examples and runs inside an existing kernel. Your next decision is whether to spend a week testing it at scale. A reviewer could still find that it works for the wrong reason, on the wrong inputs, or at the wrong point in the system. Work through the following questions in order. Each one preserves a useful finding even when it changes the decision.

### 1. Did the intervention change the examples it acts on?

An offline replay is a fair screen only to the extent that installing the intervention leaves its inputs unchanged. In [two-pass calibration](../reviews/readings/d/m8YL42U0m0.md), the new grid changes earlier rounding decisions and therefore the later values being rounded. One candidate reduced error to 91.2% of baseline on the recorded values. Upon rerunning the sweep the error reached 149.6%. A different candidate with a worse recorded fit reached 89.2% on rerun. This was a two-bit, single-layer comparison. It is enough to invalidate selection by recorded fit alone.

In [FLASHLight](../reviews/readings/b/LoTA2X1BKF.md) the problem runs in the other direction. The method changes which late predictions get evaluated at all. A verifier stops at the first unacceptable proposed token. Late positions are seen disproportionately on easy prefixes. Scoring every position at common starting points still produced 4.8% versus 46.7% flips at the first versus last slot among positive reference margins. That makes selection alone a poor explanation.

**Run both tests.** Replay both systems on the same inputs to identify where their responses differ. Let each system generate its own next inputs to measure the consequence. If the ranking reverses, find the first changed state before optimizing the local metric further.

### 2. Could a simpler version use the same information?

There are three distinct controls. Remove access to the proposed signal. Give the signal to a simpler method. Give the proposed method a simpler way to use the signal. A positive result on the first comparison never settles the other two.

| Observation | Cheap competitor | What remains worth studying |
|---|---|---|
| [QuMix](../reviews/readings/d/lNkc5LGSt4.md) found that a few early keys matter. | Give both systems exact storage for the first block. The matched-budget advantage on SDAR shrinks from 2.0 to 0.4 points at displayed precision. | Can you avoid a positional rule when the prompt format changes? |
| [TReQ](../reviews/readings/d/m6tf9gModK.md) can fit an output map without editing the packed weights. | Fit only a diagonal. On one frozen checkpoint it captures 2.22 of the 2.55 MMLU points. | When does cross-channel mixing justify its extra cost? |
| [Contextual Utility](../reviews/readings/c/W7ENwItdpD.md) found a large error when adding individually measured gains. | Clip impossible negative divergence at zero. This absorbs about 74% of the selected error on the 3B checkpoint. | Does a more sophisticated model change the chosen combination or prevent a constraint violation? |

Try to predict which competitor will fail and where. If a simple alternative works, identify the avoidable assumption it removed. That can be the scientific contribution even when the original algorithm loses.

### 3. Is the same experiment doing two different jobs?

For [MoTE](../reviews/readings/d/lnF1grFlBK.md), comparing complete recipes under a fixed expert-memory cap answers a real purchasing question. It leaves open which design change made the winner less vulnerable. For [PPCC](../reviews/readings/c/dbB7Ni8kVL.md), holding the calibration set fixed while changing the allocator reveals a different dependency. With one allocator the new calibration set improves perplexity from 18.94 to 15.82 but task accuracy falls from 59.83 to 52.10. Negative fitted sensitivities occur in 89 of 224 layers, a useful diagnostic to check before another full run.

Write the two intended conclusions above separate blank tables. A decision table compares the strongest feasible packages, giving each its own sensible settings. An explanation table swaps one component at a time on the same examples. If the package wins and the component loses, report the package advantage and keep the cause open. If the component wins on a weak starting point, repeat on a strong one before claiming a general improvement.

### 4. Is the claimed saving in the part that limits the workload?

[QuMix](../reviews/readings/d/lNkc5LGSt4.md) measures a 2.3-fold denoising-step speedup, yet its complete batch of 15 goes from 55.0 to 53.1 seconds at the aggressive setting. Most of those seconds are spent processing the long prompts. [TTQ](../reviews/readings/d/klXcnEEMjl.md) adds work during prompt processing. Its corrected Qwen3-8B rates are slightly lower than AWQ in both phases. No positive output length can amortize an extra setup cost through slower decoding on those particular measurements. Different quality could still justify the trade.

For a fixed batch, call the added setup time a and the saving per generated token s. The new system saves time after n tokens if ns exceeds a. This calculation only works when the number of tokens is the same. If an intervention changes stopping behavior, speculative acceptance or correctness, compare total seconds per successful answer under the same request stream. Also report requests that fail to fit. Timing only the survivors can reward the system that drops the hardest cases.

## How to read a four-way ablation

Suppose a reviewer asks whether two components really work together. Showing the full method beats each component on its own is a start. Measure the gain from adding A when B is absent. Then measure the gain from adding A when B is present. Subtract the first gain from the second. This asks whether adding B changes the value of A on a specified scale.

| Experiment | Neither | A | B | Both | Change in the effect of A |
|---|---:|---:|---:|---:|---:|
| [SpinQuant](../reviews/readings/d/ogO6DGE6FZ.md), learn the rotations (A) and use extra online transforms (B) | 51.5 | 52.4 | 52.4 | 68.6 | +15.3 |
| [TRAQ](../reviews/readings/d/mJmUiHJyf9.md), route scales (A) and reweight errors (B) | 68.6 | 77.5 | 76.9 | 80.2 | −5.6 |
| [One Token](../reviews/readings/d/nsIAFF5JI9.md), transplant the first (A) and second (B) down projections | 56.5 | 54.3 | 52.8 | 13.9 | −36.7 |

Read each row independently. All are points on a higher-is-better scale. The first is Mistral-7B W4A4KV4 average accuracy, starting from random Hadamard rotations at two sites. The second is Qwen2.5-VL-7B W4A8 OCRBench, starting from separate anchors. The third is Llama-3.1-8B IFEval, starting from a model rounded to nearest.

**In the first row, testing each idea separately would miss the useful combination.** Learning gains only 0.9 points until the extra transforms are present, then it gains 16.2. The first follow-up should repeat this four-cell experiment across seeds. A single unlucky random draw could exaggerate the difference. The paper already identifies wide variation between random rotations.

**In the second row, each idea helps, but some of the gain overlaps.** Routing alone adds 8.9 points. It adds 3.3 once errors are reweighted. A deployment decision should weigh the cost of dynamic routing against the latter improvement if the offline reweighting is already available. The negative difference leaves the combined model ahead.

**In the third row, a screen that changes one component at a time could clear both suspects.** The two isolated losses predict 50.6 points together. The actual pair yields 13.9. Here a negative difference means damage compounds. A donor from a healthy run also supplies a destructive pair. Change the receiving network before treating these matrices as inherently unsafe.

The [arithmetic check](../checks/research.py) uses the published cells. Each contrast is descriptive and depends on the score scale. To estimate uncertainty, keep all four outcomes from the same question together when resampling and repeat the entire four-way comparison across independent calibration draws. A ceiling on a bounded score can create apparent overlap even when mechanisms act independently.

## How the study was made

**Coverage.** The [full screen](../reviews/screen.md) joins 2,020 submission forums to 6,862 official reviews in four ICLR cycles. The original 2027 spreadsheet contains 637 submissions, including 345 formal rejections and 180 acceptances. Decisions were checked against the archived decision records. For the closest comparison I used all 181 rejections and 84 acceptances labeled both LLM and PTQ. These are automatic labels and include adjacent work such as QAT. The wider inventory supplies examples across years and applications. A forum is a submission, so a resubmission can appear again.

**Screening and close reading.** The code searches strengths, weaknesses and questions separately, using one count per theme per review. It screens every review. I selected discussions for close reading when a reviewer offered a concrete rival explanation, proposed a test, expressed an unusually clear difference of judgment, or asked for a decision that recurred elsewhere. The research-taste chapter also examines every submission satisfying a specific two-field rule. A paper can have a genuinely new question without any explicit originality language. No historical priority determination is implied. The chapters illustrate reasoning patterns and do not estimate how often reviewers are right.

**Comprehensive rereading.** The selection above describes the original pass. The team subsequently read every archived manuscript page, review and discussion note for all 1,008 regular rejections. The [cross-index](../reviews/readings/lessons.md) links the six questions to all five guides, the [original eleven](../reviews/readings/new-ideas.md) and the individual [reviewer assessments](../reviews/readings/reviewers.md). Known manuscript gaps remain on 35 submissions. The other outcomes are comparison work with partial coverage. The [current queue](../reviews/readings/ledger.tsv) retains all 2,020 submissions. The [reading log](../reviews/readings/coverage.md) separates complete extracted pages, individual reviews and other notes. The archived manuscript and a revised manuscript described in a rebuttal can differ. Keep both results attached to their own version. Do not count the same experiment reported to three reviewers as three replications.

**Sources and quotations.** [The 2027 public archive](https://huggingface.co/datasets/nielsr/iclr-2027-reviews/tree/9327bcfeb5c759588e93a604557e80a186d9e612) contains OpenReview material labeled CC BY 4.0. The [earlier snapshot](https://github.com/qhjqhj00/iclr-openreview-reviews/releases/tag/v1.0) covers 2024–26. Each block quotation in chapters 2, 3 and 6 is a contiguous excerpt from an official review or reviewer follow-up. The credit links to the exact note. Spelling and capitalization are preserved, including sentence fragments. Links to author replies identify reported experiments, which have not been independently replicated here. The archive may differ from a live, subsequently edited page. Some live pages require browser verification.

**Interpretation.** A question is not an endorsement. A forecast reconstructed from a question is our interpretation. A final review may include post-rebuttal edits. Only explicit updates or a chair's account establish a change of view. When no follow-up is archived, the reviewer's later view is unknown. Similar ratings can reflect different expectations, and year-specific rating scales should stay separate. The case comparisons are descriptive, including those with matching scores. Selective reporting, absent replies and the choice of papers with interesting debates all preclude inferring acceptance probabilities from a proposed intervention.

## Reusing the evidence

The [forum table](../reviews/forums.tsv) records year, cohort, outcome, count, link and title. Group `both` is the LLM + PTQ part of the catalog. Combine it with `catalog` for the complete original spreadsheet. The [review table](../reviews/screen.tsv) gives one row per review, its field-specific search matches and its archived rating. Filter by ID to return to the source. The [note index](../reviews/notes.tsv) records speaker, parent, chapter and the digest of each quoted passage. Individual reviewers' pseudonyms are local to a forum.

For another pass, hide the decision and the reply. Record the following before opening either. Then fill the last two rows.

| Field | What to record |
|---|---|
| Claim | One sentence specifying the resource, intervention and outcome |
| Rival explanation | A simpler account and where it predicts a different response |
| Reviewer evidence | Exact passage, note link, speaker and whether this is a question or forecast |
| Smallest test | One held-fixed quantity, one changed quantity and a meaningful margin |
| Outcome | Supported, contradicted, narrowed, unresolved or untested, with the actual numbers and source |
| Transfer | A second domain where the reasoning applies and a condition where it fails |

## Reproducibility

From the textbook root, `python verify.py --numerics` checks routes, indexed citations, quotation fingerprints and numerical probes. The textbook includes the screen and citation records. It does not bundle the raw archives. In the original research workspace, `python reviews/audit.py --archive` also rechecks the complete screen, every note ID and speaker, and exact quoted substrings. For a relocated workspace pass `--workspace PATH` pointing to the parent containing `ptq` and `tmp`.

[Survey code](../reviews/survey.py) reads the original CSV in `ptq/research_notes/review_synthesis`, `tmp/ptq_papers/manifest.csv` and the two `tmp/ptq_reviews/{early,2027}/notes.jsonl` extracts. [Source verification](../reviews/audit.py) also uses `early/matching.jsonl` for older signatures. Rebuild the screen with `python reviews/survey.py`. After editing sources, regenerate the paper and note indexes with `python reviews/audit.py --refresh` and rerun verification.
