# Reinforcement Learning Agents in Quantum Code Discovery with Argmax-Preserving Quantization

Coverage | Paper: pp. 1–15, all extracted text including references, through §7.5. No separate Appendix X or quantitative extra-seed results found | Reviews: 4/4 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · jI57OAExtD](https://openreview.net/pdf?id=jI57OAExtD) · [Reject](https://openreview.net/forum?id=jI57OAExtD&noteId=o50uCpNhT3)

## The decision to preserve

APQ tries to accelerate search for quantum error-correcting codes by quantizing a discrete-action policy. [Sections 4.1–4.3](https://openreview.net/pdf?id=jI57OAExtD#page=4) warm up a PPO teacher, freeze it and continue training an INT8 student with learned quantizer steps, a margin loss against alternative edits, softened distribution matching and a penalty on potential increases in the Knill–Laflamme residual. This is QAT. [Page 7](https://openreview.net/pdf?id=jI57OAExtD#page=7) uses 1,024 calibration states for the PTQ comparison, 300,000 warm-up steps, and six candidate edits for the residual test. [Table 2](https://openreview.net/pdf?id=jI57OAExtD#page=9) gives top-action agreement of 91.2% for plain PTQ, 95.9% for LSQ-QAT and 98.6% for APQ. Plain PTQ is slightly faster than APQ, 0.70 versus 0.72 ms. The claimed benefit over other low-bit policies is search quality.

## How the same premise earned 2, 6, 8 and 2

- [6tRT](https://openreview.net/forum?id=jI57OAExtD&noteId=C4PYrMf3Ir) asked why quantize the policy at all, objected to broad sensitivity claims, unclear terminology and five seeds. [The reply](https://openreview.net/forum?id=jI57OAExtD&noteId=u5gBU4IiPy) appeals to many actors and long trajectories and explains the simulator expense. The cited extra-seed Appendix X on [p. 7](https://openreview.net/pdf?id=jI57OAExtD#page=7) is absent. [Page 9](https://openreview.net/pdf?id=jI57OAExtD#page=9) mentions a deeper MLP qualitatively, and Tables 2–3 give means despite the response promising standard deviations for all key metrics.
- [gH2k](https://openreview.net/forum?id=jI57OAExtD&noteId=KekU8WDjZM) accepted the policy result but wanted larger systems, relevance to fault-tolerant circuit construction and the missing Figure 2 reference. [Authors](https://openreview.net/forum?id=jI57OAExtD&noteId=dt0JO1HwHJ) limit their evidence to small simulations and identify simulator cost as dominant. Transfer beyond the three [environments](https://openreview.net/pdf?id=jI57OAExtD#page=6) is prospective. Action-space size and residual evaluation can themselves grow with system size.
- [DruH](https://openreview.net/forum?id=jI57OAExtD&noteId=fTL2lBYbpX) saw general value in preserving a winner and liked the ablations, while acknowledging limited specialization. The [response](https://openreview.net/forum?id=jI57OAExtD&noteId=H19kGV2uvM) separates discrete precision points in [Figure 3](https://openreview.net/pdf?id=jI57OAExtD#page=8). This positive report offers little independent validation of the return claim.
- [YnQ6](https://openreview.net/forum?id=jI57OAExtD&noteId=gK6AZ6pz3n) partly confused numerical precision with changing the action space but asked for the missing example, frozen-teacher details and architectural sensitivity. [The revision](https://openreview.net/forum?id=jI57OAExtD&noteId=0vQigFyrRi) and [Appendix 7.2](https://openreview.net/pdf?id=jI57OAExtD#page=14) report about 30%, 20% and below 10% flips respectively in the lowest teacher-margin bin. The sufficient condition that margin exceed twice the maximum absolute logit perturbation is sound for a fixed state. The example remains qualitative. A frozen teacher’s own margin at that state cannot grow during student training.

The [chair](https://openreview.net/forum?id=jI57OAExtD&noteId=i8QkMUcn8k) credits clarity improvements and retains concerns about motivation and scale. [Appendix 7.4–7.5](https://openreview.net/pdf?id=jI57OAExtD#page=15) discloses LLM language polishing, confidentiality restrictions and deferred code release.

## Two cheap checks the reviews missed

**Trace the gradient.** In [Equation 5](https://openreview.net/pdf?id=jI57OAExtD#page=5) the candidate set comes from frozen logits and the worst residual increase from simulated edits. For a fixed state both are independent of the student. As written the added scalar has zero direct student gradient. Show the implemented dependence or policy-gradient path and compare gradients with the coefficient set to zero. [Table 3](https://openreview.net/pdf?id=jI57OAExtD#page=9) reports 98.6 versus 96.0 agreement on removing the term, which makes the omission consequential.

**Reconcile the clock.** [Page 8](https://openreview.net/pdf?id=jI57OAExtD#page=8) reports 3.8× policy speed and 2.1× codes per hour. At fixed work per code and unchanged serial overhead that requires roughly 71% of original time in policy inference. Reconcile that with the simulator-dominant reply using stage times and steps to success. For a sampled policy, replay identical states and random draws, then measure changed actions and returns separately. Argmax agreement alone cannot certify equal trajectories.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 6tRT](https://openreview.net/forum?id=jI57OAExtD&noteId=C4PYrMf3Ir) | 60 | substantive | Asks whether the proposed optimization matters to this workload and identifies overbroad claims. Does not derive the implied stage budget. |
| [Reviewer gH2k](https://openreview.net/forum?id=jI57OAExtD&noteId=KekU8WDjZM) | 60 | mixed | Distinguishes algorithmic from application novelty and suggests a related task. Accepts a reward guarantee without checking the objective. |
| [Reviewer DruH](https://openreview.net/forum?id=jI57OAExtD&noteId=fTL2lBYbpX) | 50 | superficial | Flags the discrete plotting issue and states limits of familiarity. Offers no discriminating test of decision fidelity. |
| [Reviewer YnQ6](https://openreview.net/forum?id=jI57OAExtD&noteId=gK6AZ6pz3n) | 60 | mixed | Asks for an actual ordering failure and teacher roles. Misdescribes the comparison as discretizing the underlying action space. |

<!-- checked pages=1-15 reviews=all discussion=all -->
