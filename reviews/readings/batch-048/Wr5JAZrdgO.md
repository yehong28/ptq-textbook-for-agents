# SBFA | Separate a stopped program from an incorrect answer

[Submission](https://openreview.net/pdf?id=Wr5JAZrdgO#page=1) · [Rejected](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=YWl9vTmetw) · 13 extracted pages, four reviews and twelve other archived notes. I used extracted tables and captions. The revision discussed by the chair is unavailable.

## What the evaluation measures

The authors study worst-case model integrity. Their [definition](https://openreview.net/pdf?id=Wr5JAZrdgO#page=4) concerns whether a numerical value stays inside a recorded range. This is a much narrower property than whether a user would notice degraded answers. [§5.1](https://openreview.net/pdf?id=Wr5JAZrdgO#page=5) counts exact matches and uses chance rates for multiple-choice or binary answers. A system that emits an unparseable response every time can score zero without selecting a single wrong option. A useful reliability report separates program exits, invalid responses, valid response accuracy and overall task accuracy. Include all runs.

## What each report adds

- [zDgo](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=3c3ItwIOzl) asks what practical difference remains when both an obvious runtime failure and an extreme accuracy loss would be visible to a user. [The authors](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=DtyO6i0Cm3) distinguish a program that keeps running from one that signals a numerical exception. [The reviewer](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=eZ1Ulbci8h) accepts that distinction while documenting unmarked version changes. The [last author comment](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=2Wr2ToKif8) addresses terminology. A claim about plausible answers would require its own evaluation.
- [E1du](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=S46CGQWQtS) distinguishes conditional severity from the probability of seeing a failure in service. A best-of-three statistic can also favor a variable method. [The response](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=8J4P9MFJEV) clarifies worst-case intent. [Run-level results](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=fnUHmB7pxq) support a repeated threshold crossing in selected comparisons. Underlying scores can still vary from 0 to .22 around a .25 cutoff. [The reviewer plans a change to 8](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=52ECJck0YS) while the archived rating remains 4. No probability of an incident in a deployment follows.
- [QwQA](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=aFS3Xpx3gQ) misses the generated mathematics answers in [Table 5](https://openreview.net/pdf?id=Wr5JAZrdgO#page=9), but asks for disaggregation of a pooled population. The [authors](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=MCSgT440xo) supply event counts. Without the corresponding population sizes, counts cannot compare per-item rates. [Renewed questions](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=YNdwXBuEHP) elicit [the same three-run comparison](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=vnOufeprOX) and a partial protection study. This is one set of trials in two replies. Several baseline entries differ from [Table 6](https://openreview.net/pdf?id=Wr5JAZrdgO#page=13).
- [b82p](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=SqiSI60bui) reads a residual of .01 as evidence of different task difficulty. With 100 examples it represents one match. [The answer](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=Z4DTd1isnd) distinguishes likelihood scoring from generated exact match, despite the all-exact description on p. 9. Its text says zero for the latter, its own table still prints .01. Resolve the scorer and retain unrounded counts before explaining differences between tasks. The runtime comparison also changes order with the comparator.

## The selection effect

The [chair](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=Sz167FnF9D) attributes rejection to loss of anonymity in a revision, independently of technical merit. The archived manuscript is anonymous. This is a chair report about an earlier version. A rejection label alone would invert the lesson one might draw from the score discussion. Keep the scientific questions and exclude the outcome from any tally of technical objections that decided a rejection. The [paper's disclosure](https://openreview.net/pdf?id=Wr5JAZrdgO#page=10) is about author editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [b82p](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=SqiSI60bui) | 50 | mixed | Elicits a scoring clarification and paired timing. Overinterprets one correct response and conflates timing stages. |
| [E1du](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=S46CGQWQtS) | 70 | substantive | Separates deployment assumptions from conditional failures and checks the new seed table before proposing a score change. Accepts broader realism on indirect evidence. |
| [QwQA](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=aFS3Xpx3gQ) | 70 | substantive | Follows a seed explanation with a direct request for stability evidence and challenges the pooled analysis. Overlooks a generation test. |
| [zDgo](https://openreview.net/forum?id=Wr5JAZrdgO&noteId=3c3ItwIOzl) | 80 | substantive | Tracks wording across revisions and revises two concerns independently after the reply. The missing intermediate version prevents a direct comparison. |

<!-- checked pages=1-13 reviews=all discussion=all -->
