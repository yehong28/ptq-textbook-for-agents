# Stochastic Gradient Langevin Dynamics Based on Quantization with Increasing Resolution

Coverage | Paper: pp. 1–40 of 40 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=VJLD9MquPH#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=VJLD9MquPH) · [Chair](https://openreview.net/forum?id=VJLD9MquPH&noteId=aAMehxhlZO) · [Reject](https://openreview.net/forum?id=VJLD9MquPH&noteId=5CALRheRq4)

## A bound on rounding error does not specify its distribution

The authors use quantization as part of an optimizer. Early in training a coarse grid rounds the update and a decaying term in its normalized direction helps small steps survive rounding. The grid gets finer with time. The intended benefit is a controllable analogue of Langevin noise without sampling additional random numbers (§§2–3, Appendix E.1). A separate Gaussian transformation in Appendix C.1 is considered impractical. The argument used for training instead invokes a central limit theorem on the errors within an epoch.

[JTTw](https://openreview.net/forum?id=VJLD9MquPH&noteId=S51mV5auFQ) asks the key question. How can the error be uniform when its input is produced recursively by past errors? The [authors](https://openreview.net/forum?id=VJLD9MquPH&noteId=LOeuQBSyS2) defend a standard approximation from signal processing, acknowledge difficulties for fixed states over time, and defer measurement. Equation 5 makes the distinction exact. At a given input strictly inside a cell, ordinary rounding has one possible error. At an input exactly one quarter step above a grid point it always gives minus one quarter step. A uniform marginal distribution across many inputs may still approximate the data, but it cannot justify the fixed-input conditional calculation in Eqs. 28–29 (p. 17). Marginal uniformity alone also leaves serial dependence unresolved.

[The second reply](https://openreview.net/forum?id=VJLD9MquPH&noteId=o5LbAM8Xh4) invokes accumulated Gaussian error even for Adam. The optimizer's moments still carry history. Section 5 expressly leaves analysis of the general update direction open. A useful test would record the errors in grid units by epoch and layer, compare their distribution conditional on update magnitude, and examine serial correlations and the variance of their sums. That directly tests the assumptions used in Appendix C.2.

## A stronger mathematical obstacle

[qh6T](https://openreview.net/forum?id=VJLD9MquPH&noteId=94DsLZhemb) asks what Theorem 3.3's kernel comparison establishes about optimization. The [reply](https://openreview.net/forum?id=VJLD9MquPH&noteId=rTSYdG4emg) concedes that convergence to a stationary law remains unproved and [accepts several proof corrections](https://openreview.net/forum?id=VJLD9MquPH&noteId=RrkMA1AGnu). There is a further obstruction. Equation 90 (p. 28) takes an infimum over every start and endpoint in Euclidean space. For any fixed start a probability density cannot have a strictly positive lower bound over that whole space. Its integral would be infinite. Consequently each such infimum is zero and the divergent sum required on p. 31 cannot follow. A local result also needs care. Equation 114's second-order remainder uses only the gradient component of the step. Even at the minimum of a quadratic, a random displacement with nonzero variance raises expected loss.

## The control suggested by inspecting the code

[wZWw](https://openreview.net/forum?id=VJLD9MquPH&noteId=zhGHl6ECwB) reports checking the supplied implementation and asks whether it computes in reduced precision and whether explicit noise achieves the same gain. The [response](https://openreview.net/forum?id=VJLD9MquPH&noteId=dYSf5TUDzA) confirms custom Python rounding and no direct noise comparison. The [continuation](https://openreview.net/forum?id=VJLD9MquPH&noteId=TL3m4A6TMC) offers conjectures about additive noise and nonconvex search. [The rating stood](https://openreview.net/forum?id=VJLD9MquPH&noteId=Q9aCxQjsbx). Neither resource savings nor superiority to a matched noise schedule follows.

Table 1 (p. 8) gives CIFAR-10 test accuracy 73.80 versus 63.31 for SGD at a common fixed learning rate. The 10.49-point gap differs from the 8% in §4.3. No dispersion answers qh6T's uncertainty question. Table 4 (p. 38) peaks on CIFAR-100 at 5% compensation duration, contradicting the full-duration recommendation on p. 40. Compare independently tuned optimizers with compensation alone, rounding alone and matched injected noise across repeated runs. The [chair](https://openreview.net/forum?id=VJLD9MquPH&noteId=aAMehxhlZO) left assumptions, motivation, presentation and empirical adequacy unresolved.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [qh6T](https://openreview.net/forum?id=VJLD9MquPH&noteId=94DsLZhemb) | 70 | substantive | Checks specific proof steps and asks why kernel overlap is relevant and how variable the gains are. The suspected plot mismatch is unresolved. |
| [wZWw](https://openreview.net/forum?id=VJLD9MquPH&noteId=zhGHl6ECwB) | 80 | substantive | Reports inspecting code, distinguishes a numerical update rule from lower precision arithmetic and elicits the missing direct control. No runtime evidence follows. |
| [JTTw](https://openreview.net/forum?id=VJLD9MquPH&noteId=S51mV5auFQ) | 70 | substantive | Connects the recursive update to the distribution assumption and flags optimizer memory. Suggests empirical testing without specifying how to separate conditional from marginal behavior. |

<!-- checked pages=1-40 reviews=all discussion=all -->
