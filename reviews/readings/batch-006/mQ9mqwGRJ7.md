# The Precision Cliff — An Information-Theoretic Lower Bound on Quantization for Iterative Compositional Retrieval

Coverage | Paper: pp. 1–14, all extracted text including references and appendices | Reviews: 2/2 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · mQ9mqwGRJ7](https://openreview.net/pdf?id=mQ9mqwGRJ7) · [Reject](https://openreview.net/forum?id=mQ9mqwGRJ7&noteId=3W0MUTX0rw)

## Count what the model is said to store

One compressed lookup can be good enough for a single step and fragile when reused. For a chain of independent steps with error probability δ, the chance of an entirely clean path is (1 − δ) raised to the number of steps. For five steps, a 50% clean-path target allows about 13% error per step. The paper aims to turn this intuition into a sharp storage lower bound, then predict where language models fail.

[§§3–5](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=3) define a uniform random permutation, an encoder that stores it once, and a decoder reused along a path. The proposed distortion budget assumes error locations independent of the permutation and a fixed error count. [Theorems 2–3 and Corollary 4](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=5) then claim a tight lower bound and a limiting twofold bit premium. Capacity utilization is proposed to translate this to parameter bits.

## One counterexample decides the main claim

- [Vpzz](https://openreview.net/forum?id=mQ9mqwGRJ7&noteId=zblXHqQosu) identifies the key error. A permutation of N elements has N! possibilities. An exact code needs at most the ceiling of log₂(N!) bits in total. For 4,096 elements this is about 10.56 bits per entry. Decode the exact mapping and repeat the ordinary lookup for any number of steps. The error set is always empty, hence independent of the permutation and of deterministic size. This admissible construction beats the purported 11.98-bit minimum at 1,000 hops [Fig. 2](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=6). Equation 1 prices independent uniform symbols, ignoring the permutation constraint. Its use fails even if the entire amplification argument were repaired.
- The same [review](https://openreview.net/forum?id=mQ9mqwGRJ7&noteId=zblXHqQosu) challenges missing achievability, dropped finite-size terms, informal applicability to real quantizers and tests limited to synthetic prompts. [Appendices B–D](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=11) condition on distinct visits and use average preimage counts to control rerouting, but repeated visits and dependence of wrong targets on the stored permutation require treatment. Determinism for a given checkpoint does not fix error counts over random mappings. Similar error rates across ten models do not show that the *locations* of errors are independent. [§6.1](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=6) gives no independently reproducible encoder and decoder reaching the stated rate. A numerical search invoking optimal compression cannot stand in for one.
- [pqoD](https://openreview.net/forum?id=mQ9mqwGRJ7&noteId=cTJ19gUpKZ) found the argument difficult to evaluate and asked what new decision follows beyond the known qualitative tendency. The useful part of that objection survives irrespective of opinions about writing tools. An operational claim would predict a previously unmeasured threshold and improve a precision choice over simple empirical calibration.

No rebuttal is archived. The [chair](https://openreview.net/forum?id=mQ9mqwGRJ7&noteId=OeZFeBnjmm) accepts the lossless counterexample and distinguishes storage from prompted retrieval.

## Keep a diagnostic, drop the quantitative prescription

In [Table 2](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=8), Qwen3-8B's estimated 50% threshold moves from 2.66 to 3.04 nominal bits per parameter between one and five hops. Those weights were compressed before seeing the randomly shuffled mapping **provided in context**. This tests execution under compression. The model has no obligation to encode that permutation in its weights. A smaller empirical ratio than the saturation prediction alone would be inconclusive because the paper allows redundancy. The missing independent measure of utilization and mismatched information location break the inference.

[Appendix E](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=13) further notes nominal HQQ overhead, excluded extraction failures and a near-threshold Llama estimate. [Table 8](https://openreview.net/pdf?id=mQ9mqwGRJ7#page=14) flags InternLM's full-precision ceiling. Supplying a solved chain makes attention and search easier, so the readout control only rules out an inability to reproduce a supplied chain. Keep the mapping, formats and distractors fixed, then compare a memorized mapping with one supplied only at inference. Log each hop, recovery after a wrong intermediate node and parse failures. Test on natural multi-hop examples before extrapolating a deployment premium.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [pqoD](https://openreview.net/forum?id=mQ9mqwGRJ7&noteId=cTJ19gUpKZ) | 50 | mixed | The request for a new decision is relevant. A guess about the authors’ use of AI based on readability provides no reviewer provenance evidence. |
| [Vpzz](https://openreview.net/forum?id=mQ9mqwGRJ7&noteId=zblXHqQosu) | 70 | substantive | Constructs an exact encoding cheaper than the claimed minimum by accounting for the permutation constraint. |

<!-- checked pages=1-14 reviews=all discussion=all -->
