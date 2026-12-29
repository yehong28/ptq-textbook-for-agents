# TORQUE — Optimizing What (not) to Quantize Before and After Rotation

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=aGfpzml2qT#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=aGfpzml2qT) · [Chair](https://openreview.net/forum?id=aGfpzml2qT&noteId=ezDu3jvJAD) · [Reject](https://openreview.net/forum?id=aGfpzml2qT&noteId=Nc41ksl8Ae)

## A surrogate can fail in two different ways

TORQUE splits one expected storage budget across exact exceptions before a rotation, exceptions after it and the codes for everything else. The first stage zeroes the largest coordinates but keeps the dimension fixed. The second narrows the range a truncated Gaussian codebook has to cover. Equations 4–6 and Proposition 1 (pp. 5–6, 12–13) expose a useful simplification. For a fixed threshold and codebook, expected distortion under a uniform rotation scales with the energy left after the first stage. Overwriting the original exceptions can only improve that bound. If equally sized subsets cost the same, taking the largest magnitudes minimizes the bound for each count. The largest feasible count then suffices for each codebook.

The two reductions have different failure conditions. Position-dependent prices can spoil the first. Physically removing coordinates can spoil the second because the error table changes with dimension (Appendix B). Neither the exact-retention proof nor the inclusion of the baseline in the search guarantees better observed accuracy under a fast transform.

## Check feasibility and ranking separately

[5Ctz](https://openreview.net/forum?id=aGfpzml2qT&noteId=egKzuS9sRN) accepts the expected-rate objective. A randomized Hadamard rotation on 64-dimensional KV heads could yield a different exceedance probability than the one used for budgeting. The reviewer asks for actual rates, retention frequencies, norms, counts, code identifiers, padding, fractional-bit mixtures and the named estimators’ debiasing formulas, particularly TurboQuant’s residual treatment. Appendix D excludes 160 extra bits per vector for both methods in its timing protocol, equivalent to 0.625 bits per coordinate at dimension 256. Applying that convention to the accuracy plots would be speculative. The review identifies a verification gap without establishing an overrun.

[7Ttq](https://openreview.net/forum?id=aGfpzml2qT&noteId=twzLJYmiot) asks whether the approximation changes which candidate wins. This is sharper than checking mean prediction error. Among candidates meeting a measured average rate, compare the predicted winner’s realized distortion with the best realized candidate on independent rotations. A common offset could leave every choice intact. The reviewer separately flags GIST Recall@1 losses despite lower reconstruction error (pp. 15–16), and asks for larger-model quality, memory and throughput.

[W14X](https://openreview.net/forum?id=aGfpzml2qT&noteId=a2149h6Gu8) connects finite-value precision and codebook size to the price of online selection. Joint CUDA encoding at 4.5 bits and dimension 256 costs an extra 48.4–99.7% (p. 8). Including selection on Apple hardware gives 2.08–8.85× CPU and 1.82–4.28× GPU encoding times (p. 18). Repeated decoding might amortize this, depending on the workload. A hard per-vector cap would be a separate product constraint. Page 15 discusses a fixed-count option.

## Measure the contribution that is new

Figure 5b isolates both stages only for synthetic EDEN inputs. The real Qwen2.5-0.5B experiment measures captured tensors. Moving from Figure 2 to Figure 6 also changes reconstruction, context count and KV retention policy. As 5Ctz observes, post-rotation exceptions already have a precedent in QUIC-FL. Compare each stage alone against joint selection on identical inputs at measured storage, then use those caches in inference. The [chair](https://openreview.net/forum?id=aGfpzml2qT&noteId=ezDu3jvJAD) cites unanswered concerns and recommends rejection. Page 10 discloses AI assistance on the proof, editing, implementation and evaluation, explicitly excluding translation and formulation of claims.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [5Ctz](https://openreview.net/forum?id=aGfpzml2qT&noteId=egKzuS9sRN) | 70 | substantive | Separates expected-rate compliance from a hard cap and spots two changes in the appendix KV protocol. No measured overrun or bias is demonstrated. |
| [7Ttq](https://openreview.net/forum?id=aGfpzml2qT&noteId=twzLJYmiot) | 60 | substantive | Asks whether model error reverses parameter choices and checks the GIST counterexample. No reranking is shown. |
| [W14X](https://openreview.net/forum?id=aGfpzml2qT&noteId=a2149h6Gu8) | 60 | mixed | Ties actual platform overheads to the quality tradeoff. Strict rate limits would change the stated objective. |

<!-- checked pages=1-18 reviews=all discussion=all -->
