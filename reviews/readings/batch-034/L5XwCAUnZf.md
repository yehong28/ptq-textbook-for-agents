# Learn Before You Fuse — Preserving Complementarity in Generative Recommendation

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix G.5 | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · L5XwCAUnZf](https://openreview.net/pdf?id=L5XwCAUnZf) · [Reject](https://openreview.net/forum?id=L5XwCAUnZf&noteId=CveeUvtDUt)

## When introducing a strong feature makes training worse

Can recommendation systems exploit dense features without losing a useful discrete predictor? CVGR² independently quantizes behavioral, text and graph features into semantic IDs (SIDs), alternates temporal and cross-view attention and decodes each view separately. It first learns SID prediction, then adds a graph residual. At reranking, it first learns history-conditioned relevance, freezes it and adds existing decoder evidence. The proposed ordering follows which pathway can reduce loss sooner. [§§2.2–2.4](https://openreview.net/pdf?id=L5XwCAUnZf#page=3) treat this as a qualitative hypothesis. [Appendix B](https://openreview.net/pdf?id=L5XwCAUnZf#page=15) details three beam-50 lists, their union and the ranking loss, which excludes training misses but counts evaluation misses.

[Table 1](https://openreview.net/pdf?id=L5XwCAUnZf#page=6) reports a 23.06% relative improvement in mean recall at ten against ReSID across ten Amazon categories. That spans the entire pipeline. On Baby Products (BP), [Tables 4–5](https://openreview.net/pdf?id=L5XwCAUnZf#page=8) offer a more informative diagnostic. Of 509 net additional hits over joint reranking, 415 occur where only one or two decoders found the target. A pathway weaker in aggregate retrieves targets the strongest pathway neglects.

## What the reviewers isolated

- [KvNG](https://openreview.net/forum?id=L5XwCAUnZf&noteId=HRbi5YLj3e) challenges curriculum novelty, the absence of a testable accessibility measure and dependence on particular encoders and quantizers. [The authors](https://openreview.net/forum?id=L5XwCAUnZf&noteId=shulMmkgTI) frame timing within a single task and compare balancing methods. [Their second answer](https://openreview.net/forum?id=L5XwCAUnZf&noteId=ZaXziD7UJ0) reports lower dense-only training loss at epochs 10, 50 and 100. This is consistent with early accessibility, though greater eventual capacity could also produce this ordering. Alternate representations and residual K-means retain gains after adding features. They lack the corresponding early-fusion arms. [Eq. 26](https://openreview.net/pdf?id=L5XwCAUnZf#page=21) explicitly measures magnitudes.
- [7jhN](https://openreview.net/forum?id=L5XwCAUnZf&noteId=q7hnn4zO58) detects changed learning rates, warmup, training horizon and freezing in [Appendix E](https://openreview.net/pdf?id=L5XwCAUnZf#page=18). [The matched continuation](https://openreview.net/forum?id=L5XwCAUnZf&noteId=LImjPEtqgS) gives 4.0650% recall for continued early fusion, 4.6656% for continued SID-only and 4.7149% for delayed graph addition. In a separate reranking factorial, delaying evidence gains 0.2870 points unfrozen and 0.3229 frozen. Freezing adds only 0.0160 early or 0.0519 delayed. This materially strengthens timing on BP. The reviewer also backs out the evaluation denominator from 7,712 hits and 5.1350% recall. [The answer](https://openreview.net/forum?id=L5XwCAUnZf&noteId=j2iVF77dnO) confirms 150,185 test instances versus [150,642 users](https://openreview.net/pdf?id=L5XwCAUnZf#page=17). Short sequences and reassigning unseen held-out items to training can remove evaluations. The four-seed table reports arm-wise dispersion, leaving paired uncertainty and repeated timing controls open.
- [aDtG](https://openreview.net/forum?id=L5XwCAUnZf&noteId=de2sVREWi7) requests adapted multimodal balancing baselines and separates rescuing harmful fusion from adding value to an already strong predictor. [A BP comparison](https://openreview.net/forum?id=L5XwCAUnZf&noteId=hhEkcnYxED) ranks delayed fusion above path dropout, gradient modulation, path sampling and teacher distillation. [Removal and same-length shuffling](https://openreview.net/forum?id=L5XwCAUnZf&noteId=KguOTgKzGo) confirm changed reliance. Shuffling SID histories under early fusion yields 3.6009 versus 3.6681 with deletion. After delayed fusion those scores are 1.4196 and 3.0442. That asymmetry can reflect co-adaptation. Neither operation establishes that training failed inside a specific decoder.

## What should travel to PTQ

The [chair](https://openreview.net/forum?id=L5XwCAUnZf&noteId=KJRdK5Ku36) pinpoints the remaining mismatch. Across ten categories the four-seed contrast tests adding graph features versus SID-only. The contrast against alternative ways of using those features is local to BP. Keep separate rows for omitting a correction, adding it immediately, delaying it and applying a competing balancing rule. Continue every arm under the same optimizer restart. Cross timing with freezing, report paired differences on the same examples, and count gains where the original predictor has weak support. An explanation based on learning speed should predict where the timing advantage vanishes before running the comparison.

[The authors disclose](https://openreview.net/pdf?id=L5XwCAUnZf#page=9) AI support for presentation, code debugging, testing and consistency checks.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer KvNG](https://openreview.net/forum?id=L5XwCAUnZf&noteId=HRbi5YLj3e) | 60 | substantive | Checks Eq. 26 against the proposed mechanism and requests substitutions. Does not specify an experiment that reverses accessibility. |
| [Reviewer 7jhN](https://openreview.net/forum?id=L5XwCAUnZf&noteId=q7hnn4zO58) | 80 | substantive | Independently reconstructs the hidden denominator from separate tables and designs a factorial control for timing and freezing. Multi-seed timing comparisons remain unavailable. |
| [Reviewer aDtG](https://openreview.net/forum?id=L5XwCAUnZf&noteId=de2sVREWi7) | 70 | substantive | Identifies three relevant imbalance precedents and uses the SID-only numbers to separate recovery from added value. The proposed alternatives require adaptation. |

<!-- checked pages=1-22 reviews=all discussion=all -->
