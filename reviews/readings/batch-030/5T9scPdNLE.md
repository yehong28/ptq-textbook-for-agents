# Hydra — A Navigation World Action Model with Discrete Latent Planning and Continuous Flow-Matching Execution

Coverage | Paper: pp. 1–31, all extracted text including references, through Appendix G.2 | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · 5T9scPdNLE](https://openreview.net/pdf?id=5T9scPdNLE) · [Reject](https://openreview.net/forum?id=5T9scPdNLE&noteId=c9eXGjhbNP)

## What the robot actually uses

The authors aim to avoid rendering a video for every candidate path. [Sections 3.1–3.3](https://openreview.net/pdf?id=5T9scPdNLE#page=4) combine images, odometry and motor commands, learn separate vocabularies of 2,048 visual codes and 64 codes each for poses and actions, and postpone the flow decoder until a path wins. [Equation 2](https://openreview.net/pdf?id=5T9scPdNLE#page=6) scores geometric distance, visual match, prior likelihood, predictive entropy and visual quantization error. Geometry still requires a deterministic pose decode. [Algorithm 1](https://openreview.net/pdf?id=5T9scPdNLE#page=28) perturbs continuous queries, samples discrete codes and shifts the next proposals toward the best candidate. This is a hybrid search even before continuous execution.

[Appendix G](https://openreview.net/pdf?id=5T9scPdNLE#page=31) specifies close-range goals, collision-free arrival within 0.5 m and remote A5000 inference. [Table 2](https://openreview.net/pdf?id=5T9scPdNLE#page=8) reports 10/10 unobstructed, 8/10 obstructed and 8/10 corner successes at about 0.9 seconds per plan. The package is promising. Three reviews ask what depends specifically on quantization.

## What the reviews establish

- [HyvZ](https://openreview.net/forum?id=5T9scPdNLE&noteId=eeYVmASwLn) values the physical evaluation over matching a recorded demonstration. [Table 6](https://openreview.net/pdf?id=5T9scPdNLE#page=17) favors VertiFormer on mean trajectory errors despite poor obstacle planning. But both continuous alternatives lack explicit obstacle costs and use one MPPI iteration to Hydra's three search iterations, all with 18 samples each. Giving a controller an incentive to avoid collisions changes the experiment. Also separate NWM's missed deadlines from the intrinsic quality of paths obtained after waiting over 500 seconds. The reported zero success rate cannot distinguish them. Even the accompanying prose rounds both continuous alternatives down to zero, while the Hydra-NoVQ row shows 10% on each obstructed task.
- [L9HK](https://openreview.net/forum?id=5T9scPdNLE&noteId=9L2W4nHbyf) asks for matched proposals and shared goal costs first, followed by the extra terms, and a separate calibration study. [Table 8](https://openreview.net/pdf?id=5T9scPdNLE#page=18) finds more collisions after removing each term within Hydra. On Spot the mean increases from 0.20 to 0.50 without the quantization penalty. [Figures 7 and 8](https://openreview.net/pdf?id=5T9scPdNLE#page=21) show why this leaves an open question. Textured traversable foliage can produce high errors, errors can fall after hallucinating a clear path, and pedestrians can disappear from predictions. Score each signal on held-out risk labels by scene type. Report sensitivity at a fixed false-alarm rate and how far before the hazard it fires.
- [bifJ](https://openreview.net/forum?id=5T9scPdNLE&noteId=3T01QtpYUz) distinguishes a large speed ratio against a particular NWM implementation from a measured control frequency. VertiFormer takes about 0.7 seconds. Ten trials per scenario, different inputs to reactive policies and sparse waypoint followers, and missing end-to-end timing limit stronger claims. The ethics flag carries no explanation beyond N/A. [Table 3](https://openreview.net/pdf?id=5T9scPdNLE#page=9) reports long-distance success of 40% in planning versus 100% for both Hydra followers. The authors invoke delayed decisions, while [Appendix B.8](https://openreview.net/pdf?id=5T9scPdNLE#page=22) also describes late turns from goal-blind proposals. L9HK's one-, two- and three-iteration sweep would be more diagnostic with an extra short-search arm delayed to match the longest latency.

[Mc3B](https://openreview.net/forum?id=5T9scPdNLE&noteId=c7bTYdixKb) reports that a rebuttal equalized the search budget and left unequal objectives. The archived notes contain no rebuttal, so its numbers and implementation cannot be checked. The chair retains the attribution objection. The [manuscript disclosure](https://openreview.net/pdf?id=5T9scPdNLE#page=10) reports AI-assisted drafting, grammar, related-work suggestions and debugging with author checks.

## What survives

Retain evidence that the whole package can plan locally. Test a common scoring rule at equal computational budgets, then add the new signals one at a time, including a continuous risk estimator as an alternative. If only the richer objective wins, credit the ability to supply useful scores cheaply. Claiming that discrete search itself is superior would require an advantage with equivalent information.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer HyvZ](https://openreview.net/forum?id=5T9scPdNLE&noteId=eeYVmASwLn) | 60 | substantive | Distinguishes planning quality from timeouts and spots unequal obstacle costs. Gives little detail on designing the replacement control. |
| [Reviewer L9HK](https://openreview.net/forum?id=5T9scPdNLE&noteId=9L2W4nHbyf) | 70 | substantive | Sequences matched objectives and added costs, asks for texture-specific error rates and ties iteration count to a concrete failure. No follow-up results are visible. |
| [Reviewer bifJ](https://openreview.net/forum?id=5T9scPdNLE&noteId=3T01QtpYUz) | 60 | substantive | Cross-checks the workstation and guidance inputs against the speed and success claims. Gives no basis for the ethics flag. |

<!-- checked pages=1-31 reviews=all discussion=all -->
