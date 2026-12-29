# Behavior-Aware Reward Shaping for Personalized Preference Optimization

Coverage | Paper: pp. 1–18, all extracted text including references, through Appendix G.3. The separately mentioned code supplement was not assessed | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · w23kIHf4sk](https://openreview.net/pdf?id=w23kIHf4sk) · [Reject](https://openreview.net/forum?id=w23kIHf4sk&noteId=GiGs4BxwSc)

## Does a collision carry preference information?

Generated answers seldom repeat exactly. BehaviorRM tries to recover the shared items needed for collaborative filtering by quantizing last-token embeddings of query and answer together. [§4.2](https://openreview.net/pdf?id=w23kIHf4sk#page=5) learns residual codes for semantic reconstruction and stores them offline. [Eqs. 9–12](https://openreview.net/pdf?id=w23kIHf4sk#page=6) sum learned embeddings for those codes, compare the sum with a user embedding by cosine similarity, and combine the result with a low-rank semantic reward. A pairwise preference loss trains the reward model. The two branches share the source representation. A benefit from adding a nonlinear feature map could masquerade as learning new relationships between users.

[§5.4](https://openreview.net/pdf?id=w23kIHf4sk#page=9) reports that positive interaction density in a sample of 20 users rises from 5% to 7.87% using first-level IDs. Coarsening columns can make that happen even for arbitrary groups. [Appendix D](https://openreview.net/pdf?id=w23kIHf4sk#page=15) describes three real datasets and one semi-synthetic one. Within-user splitting after filtering short histories evaluates seen-user pair ranking. [Appendix B](https://openreview.net/pdf?id=w23kIHf4sk#page=14) limits the study to reward modeling.

## What would change the conclusion?

- [7E5J](https://openreview.net/forum?id=w23kIHf4sk&noteId=h3pncIjowo) counts 12 of 16 [Table 1](https://openreview.net/pdf?id=w23kIHf4sk#page=7) margins below one percentage point against the best baseline, including losses on both PRISM Qwen rows. [Table 4](https://openreview.net/pdf?id=w23kIHf4sk#page=16) repeats only Llama3.2-1B across three seeds. Clarify which split selected hyperparameters. The sensitivity peak matching the main score of 89.44 deserves a provenance check. Matching numbers alone cannot establish test-set tuning.
- [CNhE](https://openreview.net/forum?id=w23kIHf4sk&noteId=SwcuaFxNeH) asks where the motivating sparsity actually holds. Measure cross-user reuse of responses, generators and codes by dataset and split, then compare against direct response IDs, user-by-generator factorization, a continuous branch and higher-rank LoRe. Check CoPL and other personalized baselines, anomalously low zero-shot scores and equal search budgets. This reviewer also catches a sign reversal. [Eq. 11](https://openreview.net/pdf?id=w23kIHf4sk#page=6) assigns α to text. Smaller α gives behavior more weight, reversing [Appendix G.3's explanation](https://openreview.net/pdf?id=w23kIHf4sk#page=17). A best-of-N test could extend the claim to actual choices.
- [Cj38](https://openreview.net/forum?id=w23kIHf4sk&noteId=RLf3rH5DWd) asks to inspect which pairs share codes, measure consistency and test pooling, random assignments and clustering. The paper already specifies last-token pooling and [Fig. 4](https://openreview.net/pdf?id=w23kIHf4sk#page=17) includes residual K-means with similar accuracy in three datasets. That weakens a case for the particular autoencoder. It leaves open the value of coherent grouping. Hidden layer, training status and matched random controls still matter.
- [QbCE](https://openreview.net/forum?id=w23kIHf4sk&noteId=FNGgjRSDaY) identifies two material discrepancies. On PRISM, equivalent-looking semantic branches score 52.44 versus 55.30, while fusion reaches 54.56. On RedditTLDR, the [internal semantic branch](https://openreview.net/pdf?id=w23kIHf4sk#page=8) even edges fusion 69.97 to 69.80. On PersonalLLM the Llama3.2-1B LoRe baseline moves from 89.20 in Table 1 to 87.54 ± 0.16 in Table 4. Report run identities, normalization, penalties and paired deltas before attributing any small gain.

The [chair](https://openreview.net/forum?id=w23kIHf4sk&noteId=zVFf5K6T06) records no rebuttal and cites both attribution and scope limitations. [Page 10](https://openreview.net/pdf?id=w23kIHf4sk#page=10) discloses author AI writing assistance.

## Transfer to codebook studies

Take QbCE's control literally. Permute **which examples get each code**, maintaining frequencies and the same number of trainable embeddings. Merely renaming codes preserves every group. Refit each model from scratch under matched tuning. Then ask whether held-out agreement increases for pairs sharing codes after matching on continuous similarity. A win over the shuffled control tests grouping. A further win over a matched nonlinear branch begins to isolate what discretization buys.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 7E5J](https://openreview.net/forum?id=w23kIHf4sk&noteId=h3pncIjowo) | 70 | substantive | Counts small margins and checks which backbone received repeats. The identical sensitivity point raises a question only. |
| [Reviewer CNhE](https://openreview.net/forum?id=w23kIHf4sk&noteId=SwcuaFxNeH) | 70 | substantive | Derives dataset-specific cheap alternatives, identifies the α reversal and compares ostensibly similar baselines. Claims about actual reuse need measurements. |
| [Reviewer Cj38](https://openreview.net/forum?id=w23kIHf4sk&noteId=RLf3rH5DWd) | 60 | mixed | Requests measurable within-code agreement and random groups but misses the existing residual K-means comparison. |
| [Reviewer QbCE](https://openreview.net/forum?id=w23kIHf4sk&noteId=FNGgjRSDaY) | 70 | substantive | Distinguishes a label permutation from a frequency-preserving reassignment and quantifies baseline discrepancies. No new control is run. |

<!-- checked pages=1-18 reviews=all discussion=all -->
