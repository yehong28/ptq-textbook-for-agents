# COMPOTE | One global choice or a different choice for every example?

[Submission](https://openreview.net/pdf?id=FHtrHTQA3C#page=1) · [Rejected](https://openreview.net/forum?id=FHtrHTQA3C&noteId=RxfiCIcdUl) · 26 extracted pages and all 11 notes. Neighbouring work on recommendation. Here quantization refers to partitioning a conditional distribution.

[The objective](https://openreview.net/pdf?id=FHtrHTQA3C#page=3) gradually shifts training toward the best head for the observed item. Retrieval keeps the maximum cosine across the heads. The authors hope each head represents another plausible continuation of the same history. [Tables 6–7](https://openreview.net/pdf?id=FHtrHTQA3C#page=23) make a narrower case. In Game, the oracle that sees the target raises NDCG@5 from 4.01 to 7.78. In two matched controls it stays 3.78. That demonstrates complementary candidates. [Appendix M](https://openreview.net/pdf?id=FHtrHTQA3C#page=25) offers a different interpretation of complementarity. A fixed item sector predicts almost every winning head. Even a static partition can give a large oracle advantage by removing competing items.

## Test a bound by constructing the learner it accidentally permits

[parV](https://openreview.net/forum?id=FHtrHTQA3C&noteId=VXRSAU5w9e) and [9qj5](https://openreview.net/forum?id=FHtrHTQA3C&noteId=cp9EU2zuyL) both identify the change of quantifiers on [page 18](https://openreview.net/pdf?id=FHtrHTQA3C#page=18). The winning head can vary item by item. Counting M fixed choices omits both the switching and the selection of the head functions. A proof gap alone leaves open whether the claim might still hold. Here is a separate counterexample to [the submitted Theorem 4](https://openreview.net/pdf?id=FHtrHTQA3C#page=4).

- Draw x uniformly from 40,000 values. The label is always item one of two. Each possible head is indexed by one value of x and assigns item one probability 3/4 there and 1/4 elsewhere. All probabilities are at least ε = 1/4.
- Take n = M = 10,000. Choose one head per observed input, repeating heads as needed. The winning probability is 3/4 on every training example. At least 3/4 of the population was unseen, where the winning probability is 1/4. The gap in log loss is at least 0.75 log 3 ≈ 0.824 for **every** sample.
- For one head the constant 1/4 contributes zero in expectation to the signed sum. Its remaining vector has norm at most √n/2. Applying the paper's [finite-class inequality](https://openreview.net/pdf?id=FHtrHTQA3C#page=19) to the 40,000 possible single heads bounds their Rademacher complexity by 0.5√(2 log 40000 / n). At δ = 0.05 the three terms in Eq. 7 are therefore at most 0.1842, 0.1190 and 0.0189. Their sum is below 0.323. The promised simultaneous bound fails.

[The authors concede the error](https://openreview.net/forum?id=FHtrHTQA3C&noteId=0KJ0U4bSBF) and report a replacement involving √(M/n) and shared-encoder complexity. That revision is outside this extracted PDF. The counterexample concerns the submitted result only. Plotting test NDCG against head count in [Figure 5](https://openreview.net/pdf?id=FHtrHTQA3C#page=22) could never establish a bound on the train–population gap of a different loss.

[9qj5's separate question about empty cells](https://openreview.net/forum?id=FHtrHTQA3C&noteId=cp9EU2zuyL) also matters. The [response](https://openreview.net/forum?id=FHtrHTQA3C&noteId=BRZCWytJSR) argues that zeroing a tied probability and renormalizing improves some other item. Take two heads, a point-mass target and both heads putting all mass on that target. Loss is zero. There is no other positive item to improve or probability left to renormalize. Check the number of positive-mass outcomes against the number of heads before applying such an argument.

## Three weaker claims worth keeping

- [bFPG](https://openreview.net/forum?id=FHtrHTQA3C&noteId=fL2oF1lNat) decomposes the Game gain. Of 0.70 NDCG@5 points over SASRec, 0.47 appears already in the matched single-head baseline. The remaining 0.23 includes the auxiliary loss. [Page 20](https://openreview.net/pdf?id=FHtrHTQA3C#page=20) calls the interest baselines sampled-softmax while [the reply](https://openreview.net/forum?id=FHtrHTQA3C&noteId=EQAxsPrIDQ) says MIND used full softmax. Keep that protocol discrepancy visible.
- [The category experiment](https://openreview.net/forum?id=FHtrHTQA3C&noteId=0KJ0U4bSBF) finds a trade. Recall@10 rises from 3.05 to 3.45 for secondary interests and 1.00 to 1.14 for novel categories, falling from 7.98 to 7.85 for the dominant one. [parV's follow-up](https://openreview.net/forum?id=FHtrHTQA3C&noteId=6p6Vji9489) distinguishes a helpful redistribution from evidence that single vectors conflate interests. Compare with an explicit static partition and a matched single-head diversification rule.
- [Dropping normalization](https://openreview.net/pdf?id=FHtrHTQA3C#page=14) almost preserves the benchmark means. Equal rankings would require checking score margins against head-specific offsets or comparing lists query by query. A deployable speed claim needs timed parallel searches plus merge and recall at the chosen index settings. [The chair](https://openreview.net/forum?id=FHtrHTQA3C&noteId=28oWVtsOfe) retains the deployment and attribution concerns despite the [additional Yelp results](https://openreview.net/forum?id=FHtrHTQA3C&noteId=Kit5lbTGIN).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [bFPG](https://openreview.net/forum?id=FHtrHTQA3C&noteId=fL2oF1lNat) | 70 | substantive | Reconstructs the gain across two tables and notices the training protocol. Inferring under-tuning from the ranking remains conjectural. |
| [parV](https://openreview.net/forum?id=FHtrHTQA3C&noteId=VXRSAU5w9e) | 80 | substantive | Locates both lost choices in the proof and interprets the new subgroup reversal in discussion. Representation analysis alone would still leave causal attribution open. |
| [9qj5](https://openreview.net/forum?id=FHtrHTQA3C&noteId=cp9EU2zuyL) | 70 | substantive | Checks two discrete edge cases in addition to the changing winners. The dependence is described imprecisely and no follow-up verifies the revised proof. |

<!-- checked pages=1-26 reviews=all discussion=all -->
