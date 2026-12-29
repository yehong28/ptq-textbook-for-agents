# Decoupled Multi-Codebook Quantization

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0D7ikGwiUp#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=0D7ikGwiUp) · [Chair](https://openreview.net/forum?id=0D7ikGwiUp&noteId=E6hYy1l4X8) · [Reject](https://openreview.net/forum?id=0D7ikGwiUp&noteId=D3RZWoqgmk)

## Who earns the improvement after search?

DMQ learns to select codewords for compressed vector retrieval. Individually nearest vectors can sum to a poor reconstruction. In Appendix A’s scalar example the target is 1 and separate nearest choices give 0.8 + 0.7, although 0.8 + 0 is closer (p. 12). A shared transformer predicts additive code indices jointly or from successive residuals. The latter still depends on earlier codeword values through subtraction. Both variants avoid direct distance comparisons in their routing logits (Eqs. 4–14, pp. 4–5).

After pretraining, assignments and codewords are optimized jointly for reconstruction with load balancing. The reported comparisons also use six coordinate-refinement sweeps for parallel DMQ or beam width five for residual DMQ (p. 14). Table 1 on p. 8 shows a strong parallel result on BigANN1M at 16 bytes. Mean squared error drops from 0.98 for LSQ to 0.75, while recall at one rises from 51.1 to 55.9. Why it improved is a different question.

## Two kinds of evidence from a single table

[qkpM](https://openreview.net/forum?id=0D7ikGwiUp&noteId=hn7c66newG) catches a violation of a mathematical invariant. Exact coordinate minimization with fixed codebooks cannot increase reconstruction error. Table 3 on p. 9 shows residual error rising after refinement. The [authors correct swapped rows](https://openreview.net/forum?id=0D7ikGwiUp&noteId=vb7TFfpJi0) to 2.02 before and 1.96 after. The same reply identifies the table as BigANN1M at eight bytes. Parallel DMQ gives 1.83 directly, 1.77 after refinement and 1.78 with random initialization followed by refinement. With random starts and the same refinement LSQ gives 2.39. This singles out learned codebook quality while leaving open whether the training router helped produce those codebooks. Earlier compositional coding also learned assignments jointly. [qkpM maintains 2](https://openreview.net/forum?id=0D7ikGwiUp&noteId=imXNpL1jBA).

[rQ6H](https://openreview.net/forum?id=0D7ikGwiUp&noteId=0RlvZKjCu9) cites separate projections and codebooks in wav2vec 2.0, questions model cost and asks about soft residuals during training. The [authors](https://openreview.net/forum?id=0D7ikGwiUp&noteId=rttccEsgTK) specify Gumbel noise absent from Eq. 7, straight-through estimation only for an ablation, and annealing to soften the switch to hard inference. Normalization can redirect probability to unused codes, with no guaranteed utilization. [The reviewer](https://openreview.net/forum?id=0D7ikGwiUp&noteId=pUNOxi7jjl) retains concerns about added encoder capacity and unavailable revisions. Theorems 4.1–4.2 compare fixed-vector assignment rules and say little about fully adaptable encoders and decoders.

[UBxA](https://openreview.net/forum?id=0D7ikGwiUp&noteId=rUbhsoeUty) points to omitted recent benchmarks, inconsistent variant rankings, missing uncertainty and untested downstream losses. The [new interaction measurements](https://openreview.net/forum?id=0D7ikGwiUp&noteId=gJ1uuFmyIy) compare average perturbations. Equation 47 on p. 14 instead requires dominance for every coordinate alternative. The [second reply](https://openreview.net/forum?id=0D7ikGwiUp&noteId=j6z9IcgVRU) acknowledges limited training objectives and gives total timings without matched search costs. [UBxA](https://openreview.net/forum?id=0D7ikGwiUp&noteId=1Yh0hL46ki) remains unconvinced in the absence of QINCo-family comparisons.

## What to retain

The [chair](https://openreview.net/forum?id=0D7ikGwiUp&noteId=E6hYy1l4X8) recommends [rejection](https://openreview.net/forum?id=0D7ikGwiUp&noteId=D3RZWoqgmk) over novelty and attribution. Cross the assignment used for training with the assignment used at inference, then plot quality against refinement cost. Random initialization catching up after search is compatible with a router valuable during training or when serving without search.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [qkpM](https://openreview.net/forum?id=0D7ikGwiUp&noteId=hn7c66newG) | 70 | substantive | Uses monotonicity to expose swapped rows, then separates runtime routing from training. The follow-up leaves the remaining concerns unspecified. |
| [rQ6H](https://openreview.net/forum?id=0D7ikGwiUp&noteId=0RlvZKjCu9) | 70 | substantive | Identifies separate assignment and value parameters in earlier code and presses the model-capacity question after rebuttal. The requested general theorem exceeds the fixed-vector claim. The paper discloses AI editing on p. 10. |
| [UBxA](https://openreview.net/forum?id=0D7ikGwiUp&noteId=rUbhsoeUty) | 70 | substantive | Specifies competing results and conditions for changing the score, then checks which tests arrived. Equal post-search errors still leave a possible training role for the router. |

<!-- checked pages=1-14 reviews=all discussion=all -->
