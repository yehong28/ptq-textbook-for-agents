# The Geometry of Robust Symbolic Computation in Neural Networks

Coverage | Paper: pp. 1–50 of 50 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: both reviewer follow-ups, chair report and decision. Referenced author responses are absent from the archive

[Manuscript](https://openreview.net/pdf?id=BBFrNtanEm#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BBFrNtanEm) · [Chair](https://openreview.net/forum?id=BBFrNtanEm&noteId=jEXKSBp90m) · [Reject](https://openreview.net/forum?id=BBFrNtanEm&noteId=K8JUAJkBqM)

## A correct final answer can hide an invalid execution

A system uses a continuous code to pass each symbolic result into the next operation. Checking its table of outputs on ideal inputs misses a basic problem. With a threshold of 0.5, both 0.4 + 0.6x and 2.5x decode as identities on 0 and 1. Compose them and 0 becomes 0.4, then 1 (p. 14). Decoding and replacing intermediate outputs with ideal codes would change the system.

The authors distinguish two directions of containment. An outer enclosure lying inside the intended decoder cell proves correctness. An inner ball proves that **every point** in that ball can actually occur. If distinct terminal symbols each have a closed reachable ball of radius a around a center in [−B,B]ᵈ, deterministic correct decoding requires center distances strictly above 2a in the maximum norm. Theorem 4 and Proposition 1 (pp. 5, 28–30) give a ceiling of ⌈B/a⌉ᵈ symbols and a matching finite ReLU construction under specified dynamics. At first contact in Table 2 (p. 8), volume still permits all 81 symbols. The integer bound permits at most 64. An optimized subset of that particular grid holds only 25. A shared scalar disturbance can produce the same outer radius while reaching only a line.

## What survives the change from designed to learned systems

[MbSU](https://openreview.net/forum?id=BBFrNtanEm&noteId=AyVSMSLGep) values the construction and evidence of hidden errors, but points out that the local bound discards cancellations. On the learned 128-dimensional addition models, 12,800 distinct perturbed executions pass. None of 11,520 enclosure tests, including hybrid zonotopes, proves regional closure (p. 47). Even full numerical endpoint rank fails to yield a positive inner radius around the target code. In three cases tiny estimates around the nominal endpoint vanish after accounting for its offset. These are failures to prove a property, leaving open what a stronger verifier would find.

[6cmc](https://openreview.net/forum?id=BBFrNtanEm&noteId=0xzo6GsSCq) questions how much of the theory goes beyond standard verification and packing, requests clearer definitions and prior art, and asks for larger certified examples. One useful positive control is the fully learned four-dimensional system (p. 48). At one radius pair 438 of 480 transitions certify under neighborhood training. All doubling transitions certify across all tested radii and seeds, yet no seed certifies the entire three-operation family. [6cmc maintains the score](https://openreview.net/forum?id=BBFrNtanEm&noteId=aMOZZfxVOO) over relevance and presentation.

[48vH](https://openreview.net/forum?id=BBFrNtanEm&noteId=HUNL1z40JO) separates representation capacity from the cost of implementing and certifying the computation. A gate per state can require exponentially many gates. The experiment attaining the bound fixes the gates and local slope, learning just 64 translation parameters (pp. 48–50). [48vH credits a circuit construction in rebuttal](https://openreview.net/forum?id=BBFrNtanEm&noteId=7Af32mwdVZ) while retaining doubts about efficient certification of learned networks. The [chair](https://openreview.net/forum?id=BBFrNtanEm&noteId=jEXKSBp90m) reports revised exposition and new propositions but three weak rejections. The local archive lacks the rebuttal itself.

## A test worth taking to other recurrent models

In Table 3 (p. 9), two-bit **state** quantization with FP64 weights leaves neighborhood-trained models at 96.88% terminal accuracy. All tested 512-step paths contain an error. Quantizing only the terminal state gives 100% on both measures. The repeated protocol also quantizes initialization. Cross initialization precision with subsequent update precision and log first errors and recoveries. This isolates where precision matters, while keeping the claim separate from a universal bit threshold or a theorem about continuously reachable balls.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [MbSU](https://openreview.net/forum?id=BBFrNtanEm&noteId=AyVSMSLGep) | 70 | substantive | Identifies cancellation discarded by the local comparator. Its failure does not establish superiority over stronger local estimates. |
| [6cmc](https://openreview.net/forum?id=BBFrNtanEm&noteId=0xzo6GsSCq) | 60 | mixed | Questions what prior verification results already imply and revisits relevance after clarification. Much of the objection concerns exposition. |
| [48vH](https://openreview.net/forum?id=BBFrNtanEm&noteId=HUNL1z40JO) | 70 | substantive | Prices the per-state construction separately from representation capacity and revisits practicality after the circuit response. |

<!-- checked pages=1-50 reviews=all discussion=all -->
