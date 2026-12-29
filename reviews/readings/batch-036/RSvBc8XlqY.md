# Lagrangian–Hamiltonian Flows | When a sophisticated explanation changes no predictions

[Manuscript](https://openreview.net/pdf?id=RSvBc8XlqY#page=1) · [Rejected](https://openreview.net/forum?id=RSvBc8XlqY&noteId=iyfb3MwdpL) · Read all 24 pages of extracted text, three reviews and all seven other archived notes. Figure captions only for sample outputs. The reference to geometric quantization is a neighboring use of the term, unrelated to low-bit weights.

## What theory did the authors intend to contribute?

A moving image can change because a pattern moved or because its colors changed. A full-band cosine interpolation gives the grid image a smooth spatial extension F. Introduce a channel probe a. The derivative of aᵀF with respect to a is the color itself, and its spatial derivative is the sensitivity of that probe to motion. These two derivatives define an exact Lagrangian graph. Recovery is exact since all grid samples are retained. The dimension of an individual graph does not measure the number of parameters needed to represent the whole image family. [Construction](https://openreview.net/pdf?id=RSvBc8XlqY#page=4) · [Proof](https://openreview.net/pdf?id=RSvBc8XlqY#page=15)

The Hamilton–Jacobi condition describes when the ambient dynamics carry a prescribed graph family into itself. In the chosen parameterization image velocity v equals the source r minus the spatial Jacobian times the transport u. Add a field d to u and add the spatial Jacobian times d to r. The predicted velocity stays unchanged wherever admissible. The submission explicitly [acknowledges this ambiguity](https://openreview.net/pdf?id=RSvBc8XlqY#page=17). A theorem showing every smooth image path can be realized can organize a design, but it supplies no unique motion estimate or accuracy advantage.

## A reviewer and a chair both missed the same equation

[h3ER](https://openreview.net/forum?id=RSvBc8XlqY&noteId=YTYamReVDZ) argues the physical motivation recedes to an ordinary brightness-change equation, the probe disappears before training and the result permits every image path. These are consequential points about attribution. The report also asserts that the paper constructs no Hamiltonian and lacks latent memory. The [chair](https://openreview.net/forum?id=RSvBc8XlqY&noteId=hiHYVk1Bzr) endorses the first assertion.

Check [Proposition A.6, Eq. 21](https://openreview.net/pdf?id=RSvBc8XlqY#page=16). It explicitly constructs H = ξᵀU − aᵀR for the prescribed trajectory and an admissible transport. The [implementation](https://openreview.net/pdf?id=RSvBc8XlqY#page=20) does not evaluate H during image sampling. Both facts can hold. [Appendix B](https://openreview.net/pdf?id=RSvBc8XlqY#page=18) describes a recurrent state with attention over history and six recent states. A categorical inability to retain information through occlusion does not follow. Test hidden-object recovery as a function of the occlusion interval. The [reply](https://openreview.net/forum?id=RSvBc8XlqY&noteId=emZIDCxIoq) defends the derivation and promises shorter motivation. [h3ER](https://openreview.net/forum?id=RSvBc8XlqY&noteId=vq19GYqbJp) remains unconvinced that the derivation changes the empirical argument.

This reviewer explicitly disclaims AI generation. The chair's speculation concerns the **submission**, whose [own disclosure](https://openreview.net/pdf?id=RSvBc8XlqY#page=10) includes mathematical checks, software and feedback on experiments. Neither statement verifies the scientific criticism. The chair explicitly relies on the reviewer, so the repeated assertion counts as one line of reasoning.

## What would actually settle it?

[wCfB](https://openreview.net/forum?id=RSvBc8XlqY&noteId=bUq0gAfXdJ) separates two experiments. The matched image comparison keeps backbone, objective, updates and solver, adds 2,306 parameters to roughly 39.6 million and changes FID from 3.8241 to 3.5809. All three solver budgets use the same trained pair. The primary video study also changes history processing, future planning, feedback, auxiliary supervision and the numerical solver. Its 18.6 MSE and reported 13.1G operations compare to published recurrent methods. A source-only update and an ordinary warp plus source in **that same video network** are missing. [tA5p](https://openreview.net/forum?id=RSvBc8XlqY&noteId=qEWEirZWTD) also asks about simpler alternatives and recent competitors. The paper already limits the image claim to a matched demonstration. That part does have a controlled baseline. [tA5p's follow-up](https://openreview.net/forum?id=RSvBc8XlqY&noteId=mGlYszc6uG) reports no direct answer.

The [response](https://openreview.net/forum?id=RSvBc8XlqY&noteId=Ycj4ktUqqK) confirms a full ten-in, ten-out trace, batch one, FP32 and one operation per fused multiply-add. [Page 21](https://openreview.net/pdf?id=RSvBc8XlqY#page=21) specifies two steps per forecast frame and 24 stencil recurrences per internal interval. Even one interval at every step requires 480 recurrences over ten frames. The number can grow with predicted motion, and the maximum over a batch sets the subdivision. A profiler name leaves unresolved which stencil operations it counts. Legacy SSIM settings likewise explain why the range is two on clipped unit data without establishing comparator parity. [wCfB's reply](https://openreview.net/forum?id=RSvBc8XlqY&noteId=xOa1VLt5Kd) keeps the comparability concern.

For PTQ, try subtracting the theory from the actual code. Identify the resulting update, what alternatives the mathematics rules out, and what new measurement it predicts. When all decompositions can realize the same function, compare their optimization, admissible parameters, precision sensitivity and runtime under matched constraints. That is where a real benefit can remain.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [tA5p](https://openreview.net/forum?id=RSvBc8XlqY&noteId=qEWEirZWTD) | 60 | mixed | Bounds their own geometry expertise and cites a concrete external comparison, but overgeneralizes the protocol objection across image and video experiments. No direct rebuttal. |
| [wCfB](https://openreview.net/forum?id=RSvBc8XlqY&noteId=bUq0gAfXdJ) | 70 | substantive | Reads through to transport-dependent subdivision and notices the unusual SSIM range. Acknowledges the response while retaining the protocol objection. No independent trace. |
| [h3ER](https://openreview.net/forum?id=RSvBc8XlqY&noteId=YTYamReVDZ) | 80 | mixed | Explicit denial of AI generation, specific reading of the realizability result and a response to the authors on teaching notation. A self-report cannot establish every step. The Hamiltonian and latent memory objections conflict with the appendix. |

<!-- checked pages=1-24 reviews=all discussion=all -->
