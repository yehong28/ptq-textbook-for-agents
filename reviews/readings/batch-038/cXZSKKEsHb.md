# Rambling on Repeat? Exact First-Exit Laws and Minimal Intervention for Verbatim LLM Loops

Coverage | Paper: pp. 1–26, all extracted text including references, through Appendix J | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · cXZSKKEsHb](https://openreview.net/pdf?id=cXZSKKEsHb) · [Reject](https://openreview.net/forum?id=cXZSKKEsHb&noteId=j6nRsiQaEZ)

## Three ways to say a loop ended

The paper wants a cheap control for exact repetition after detection. [§3.1](https://openreview.net/pdf?id=cXZSKKEsHb#page=3) distinguishes repeating tokens from repeating hidden states. Until the first deviation from a stored greedy text, the stochastic decoder has the same context as that reference. Multiplying the conditional probabilities of matching the next token therefore gives the exact finite survival curve [Theorem 2(i)](https://openreview.net/pdf?id=cXZSKKEsHb#page=4). Extending a single lap indefinitely to obtain a mean exit time adds the assumption of repeating **hazards**. The smallest gap then governs the low-temperature exponent. The [temperature pulse](https://openreview.net/pdf?id=cXZSKKEsHb#page=5) also relies on the stored profile or a suitable upper envelope.

The [guard](https://openreview.net/pdf?id=cXZSKKEsHb#page=6) has a different proof. On each live step it sets a floor on the probability of leaving the set of continuations that sustain the match. At length 8 with limit 24 and failure budget 0.05 this floor is about 0.171. [Appendix A.6](https://openreview.net/pdf?id=cXZSKKEsHb#page=17) multiplies conditional survival bounds over 16 steps. The KL minimum is local for the required floor. Neither that proof nor the guarantee against one uninterrupted match ensures useful output after a departure, or excludes another match later in the request.

## How to adjudicate the split

[EJJN](https://openreview.net/forum?id=cXZSKKEsHb&noteId=XEjBAXIJzC) supports the guard but asks how often capture occurs, what top-20 truncation changes, whether the average intervention hides expensive outliers and whether simple prompt screening would protect intended repetition. [Table 7](https://openreview.net/pdf?id=cXZSKKEsHb#page=23) distinguishes 355 cap events in 3,000 unscreened samples from a follow-up enriched with those 355 and 355 matched controls. Fresh branches from the 710 prefixes yield 218 versus 36 cap events at 52.96 nats average cost. The latter 5.1% is conditional on selection. Its proximity to 5% cannot establish a per-episode guarantee at the request level. [Table 6](https://openreview.net/pdf?id=cXZSKKEsHb#page=23) shows why checking quality matters. A strict checker fails on both arms of all 60 intended-repetition tasks, while a blinded model judge finds a 1.40-point fidelity loss. Screening and the distribution of user-visible harm remain open.

[yv95](https://openreview.net/forum?id=cXZSKKEsHb&noteId=izXdOWOjAE) likes the rising gaps and guard but challenges the frozen-profile validation, loose practical bounds, physical terminology and absence of stop, restart or DRY controls. The [example](https://openreview.net/pdf?id=cXZSKKEsHb#page=18) rises from 0.56 to 0.97 mean token probability over six laps. A frozen lap is a poor model of that transient. The criticism needs two qualifications. [GPT-2 sampling](https://openreview.net/pdf?id=cXZSKKEsHb#page=7) independently checks finite-trace survival, including censoring. Also, a full softmax hazard depends on all deficits at finite temperature. Only the low-temperature exponent is determined by the runner-up alone. The [server comparison](https://openreview.net/pdf?id=cXZSKKEsHb#page=25) instead fits upper bounds from retained logits and simulates exits from those same rows. It cannot independently validate real future hazards. The guard proof survives this objection.

[zkLD](https://openreview.net/forum?id=cXZSKKEsHb&noteId=5XiMonJoYW) finds the scope and link to Theorem 1 obscure, questions reproducibility and asks whether the paper was mostly AI-generated. [Appendix C](https://openreview.net/pdf?id=cXZSKKEsHb#page=18) gives sample prompts, an exact loop and a path for the complete list. The claim that examples and rates are missing overlooks that evidence. The [authors](https://openreview.net/pdf?id=cXZSKKEsHb#page=10) disclose AI-generated prompts, script assistance and editing, and reserve derivations and interpretation to themselves. The question supplies no contrary evidence. The [chair](https://openreview.net/forum?id=cXZSKKEsHb&noteId=Yrn60GQ5QC) credits terminology clarifications but retains baseline and framing concerns. The referenced rebuttal is absent from the archive.

## PTQ lesson

[Table 2](https://openreview.net/pdf?id=cXZSKKEsHb#page=9) compares approximately 4.2 and 3.1 bits per weight. Capture rates are 17/100 and 21/100 despite 77/100 generations diverging within ten tokens. [Appendix E](https://openreview.net/pdf?id=cXZSKKEsHb#page=22) separately reports 20 of 56 GPT-2 pairs changing risk status between floating-point precisions. Record the full paired transition table and compare controls from identical risk prefixes. Similar marginal rates can coexist with substantial changes in who enters the evaluation.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer EJJN](https://openreview.net/forum?id=cXZSKKEsHb&noteId=XEjBAXIJzC) | 60 | substantive | Asks for the cost distribution and prompt-screening rescue. Does not reconcile incidence and selected-prefix endpoints. |
| [Reviewer yv95](https://openreview.net/forum?id=cXZSKKEsHb&noteId=izXdOWOjAE) | 70 | substantive | Uses the reported six-lap confidence drift to challenge extrapolation and separates the guard from the physical analogy. Overstates sufficiency of a single gap. |
| [Reviewer zkLD](https://openreview.net/forum?id=cXZSKKEsHb&noteId=5XiMonJoYW) | 50 | misplaced | Identifies a readability problem but overlooks explicit rates and an example. The AI question provides no evidence about either author or reviewer reasoning. |

<!-- checked pages=1-26 reviews=all discussion=all -->
