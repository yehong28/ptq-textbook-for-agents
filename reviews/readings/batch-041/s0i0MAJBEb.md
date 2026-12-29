# FIRA — Fixed-Support Intervention and Readout Audit for Visual Token Pruning

Coverage | Paper: pp. 1–54 of 54 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 1 author reply and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=s0i0MAJBEb#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=s0i0MAJBEb) · [Chair](https://openreview.net/forum?id=s0i0MAJBEb&noteId=CaeaD9ls6d) · [Reject](https://openreview.net/forum?id=s0i0MAJBEb&noteId=Gx4klOnrXH)

## How much of a hidden effect would a guesser produce?

FIRA asks whether judgments of visual-token selection survive changing what happens to unselected tokens and how answers are scored. With each selector’s positions fixed, compare deletion and zeroing. A one-token output that falls outside the accepted set can still rank the gold option first among allowed tokens. Call this event R. With common aliases and tie breaking, actual correctness equals restricted correctness minus R (p. 4 and Appendix L, p. 21). Compare the two selectors’ zero-minus-delete shifts in R by subtraction (J) and averaging (L). Large L need not imply failures on the same questions. On Qwen A-OKVQA, L is 25.25 points but just 169 of 800 items fail this way under both zeroing arms (pp. 31, 33). The historical LLaVA NF4 and FP16 comparison also recomputes attention supports, leaving precision confounded (p. 12).

[LJ9p](https://openreview.net/forum?id=s0i0MAJBEb&noteId=Q2tLZvZXJC) supplies a sharper null than checking whether L exceeds zero. Given each invalid output, suppose the restricted decision is uniformly random among the listed options. Weight this chance credit by observed invalidity item by item. On 429 OCRBench-v2 confirmation questions, actual and restricted accuracy average 1.40% and 20.75% under zeroing (Table 29, p. 45). The [reply to o2ft](https://openreview.net/forum?id=s0i0MAJBEb&noteId=8ynTebadAx) estimates **20.98 points expected from guessing versus 19.35 observed**, leaving −1.63 points. The unconditional uniform benchmark is different at 21.80% (p. 8). The reply infers lost visual discrimination from the collapse in answer mass and preference for C. Testing dependence on the image still needs a source swap or blind control.

## A comparison worth rescuing

[GLam](https://openreview.net/forum?id=s0i0MAJBEb&noteId=LgMXiBpMgb) asks which practical choice this crowded audit would change. LJ9p supplies a candidate tucked inside Table 32 (p. 50). Under physical deletion on 194 MonkeyOCR receipt groups, high-norm selection leads DivPrune 67.53% to 57.73% for freely generated exact matches. Restrict greedy decoding to four candidate strings and it trails 86.60% to 87.11%. This 10.31-point swing motivates a paired interval on the change. The tiny reverse lead alone cannot establish superiority. The original intervals in Table 31 test a different interaction involving zeroing, partial character credit and whole-sequence likelihood. The restricted greedy outcomes were reconstructed from saved probabilities (pp. 50–51).

[o2ft](https://openreview.net/forum?id=s0i0MAJBEb&noteId=dh2ab9B0pK) asks about native sites, milder replacements, open generation and the larger 47.20-point loss **within** the candidate task. The reply discusses finite sets. The identity requires matched greedy prefixes and ties (pp. 35–36). An arbitrary rubric cannot guarantee it. Layer 2 still allows two earlier layers of visual mixing (p. 42).

[o2ft holds](https://openreview.net/forum?id=s0i0MAJBEb&noteId=lOVGBanm6G) despite reporting most concerns resolved. The [chair](https://openreview.net/forum?id=s0i0MAJBEb&noteId=CaeaD9ls6d) cites impact and generality in rejection and reports LJ9p held. Both archive formats lack that follow-up, part one of the reply and direct replies to GLam or LJ9p. The requested paired interval and modern mean-replacement check remain unverified here. Appendix O (p. 27) discloses AI help throughout, including translation and separate agent checks.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [LJ9p](https://openreview.net/forum?id=s0i0MAJBEb&noteId=Q2tLZvZXJC) | 70 | substantive | Derives a receipt contrast from four cells and designs an invalidity-conditioned guessing benchmark. Neither provides a paired uncertainty estimate in the archived exchange. |
| [GLam](https://openreview.net/forum?id=s0i0MAJBEb&noteId=LgMXiBpMgb) | 50 | mixed | Asks for a pruning decision changed by the audit, a useful significance criterion. Leaves the promising deletion contrast in Table 32 unexplored. |
| [o2ft](https://openreview.net/forum?id=s0i0MAJBEb&noteId=dh2ab9B0pK) | 60 | substantive | Connects the layer-2 intervention to earlier visual mixing and singles out the larger candidate loss. Does not explain which concern survived the reply. |

<!-- checked pages=1-54 reviews=all discussion=all -->
