# SP-QAT — Spectral-Preserving Quantization-Aware Training for Extreme Low-Bit Vision-Language-Action Models

Coverage | Paper: pp. 1–21, all extracted text including references and appendices A–M. Revised experiments are attributed to responses. Some figure labels are illegible in extraction | Reviews: 3/3 | Discussion: 12/12 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · rj4obAa7ez](https://openreview.net/pdf?id=rj4obAa7ez) · [Reject](https://openreview.net/forum?id=rj4obAa7ez&noteId=PQRR2m249i)

## Why a better diagnostic still needs an intervention

SP-QAT tries to keep a vision-language-action policy usable when the language backbone's linear weights have only four levels. [§3.2, pp. 4–5](https://openreview.net/pdf?id=rj4obAa7ez#page=4) proposes a diagnosis for CogACT. With standard learned step sizes at two bits the effective rank of the features rises from about 52 to 122 and energy in action-sensitive directions falls to about 14% of its original value while random directions gain energy. This motivates three changes [§§3.3–3.5](https://openreview.net/pdf?id=rj4obAa7ez#page=6). Quantize the merged pretrained plus low-rank weights, soften clipping gradients and change how outliers contribute to scale updates, then reweight low-noise timesteps and hard examples. The training loss contains no direct projection onto the diagnostic subspace.

[Tables 1–2](https://openreview.net/pdf?id=rj4obAa7ez#page=8) show 52.3% versus 51.3% full-precision success in domain on CogACT, and 53.8% versus 56.4% on π0. Only CogACT is tested across embodiments, losing 6.1 and 5.3 points. [Table 4](https://openreview.net/pdf?id=rj4obAa7ez#page=9) reports 24 versus 26 successful physical trials out of 40, and latency of 151 versus 241 ms. [Appendix H](https://openreview.net/pdf?id=rj4obAa7ez#page=15) identifies remote A100 inference. These data demonstrate closed-loop feasibility with a server.

## What moved a reviewer

[EFdQ](https://openreview.net/forum?id=rj4obAa7ez&noteId=xhjDE3Ntpy) valued the two policy families but recognized the inherited L4Q parameterization. Why should a spectral diagnosis imply these local gradient rules, do the rules each help and are they particularly important for action generation? The [authors](https://openreview.net/forum?id=rj4obAa7ez&noteId=vtQFJN21RU) concede the shared parameterization and distinguish asymmetric initialization and per-channel granularity. Their [separate ablations](https://openreview.net/forum?id=rj4obAa7ez&noteId=Jxy7YoICcp) report CogACT success of 17.5% with the low-rank base, 35.2% with the soft mask alone, 33.1% with scale regulation alone and 44.0% with both. The π0 sequence is 25.2%, 39.7%, 36.7%, 53.8%. Each rule adds value in those runs. The joint gain need not exceed the sum of individual gains.

[Prismatic-7B on POPE](https://openreview.net/forum?id=rj4obAa7ez&noteId=PJMVaKKcVp) improves from 76.24% with LSQ to 78.62% with the combined modifications. [EFdQ raised the score](https://openreview.net/forum?id=rj4obAa7ez&noteId=QG1iksE3AU) after the additional ablations and VLM control, asking that PA-LoQ be credited as an adaptation and the motivational link called indirect. The [authors agreed](https://openreview.net/forum?id=rj4obAa7ez&noteId=EcwW0T4f8D). Data, task and metrics differ across the comparison, leaving the cause of the difference unresolved.

[pUJp](https://openreview.net/forum?id=rj4obAa7ez&noteId=UR8nQpv1wG) requested the missing subspace definition, component-level measurements, edge timings, ActQuant, a scoped abstract and caption repair. [The response](https://openreview.net/forum?id=rj4obAa7ez&noteId=Xoe2CcAMV5) identifies the leading right singular vectors of the action Jacobian, acknowledges no physical edge measurement and reports 96.4% versus 91.5% for ActQuant on π0.5 LIBERO. BitVLA's 96.0% is quoted. [The new diagnostic table](https://openreview.net/forum?id=rj4obAa7ez&noteId=pUUsHZCPx7) tracks success with increasing energy retention from 0.142 to 0.908. Several quantities co-move, including the trained action head [Algorithm 1](https://openreview.net/pdf?id=rj4obAa7ez#page=13). Selectively restoring these directions versus random equal-energy directions with that head frozen would test their causal role.

[5FSZ](https://openreview.net/forum?id=rj4obAa7ez&noteId=HKCiD3BhUA) questioned model age and the gain over FP16. [The reply](https://openreview.net/forum?id=rj4obAa7ez&noteId=PBRr7RynPK) adds LIBERO results for π0.5 and GR00T N1.5, losing 0.6 and 1.0 points, and suggests curriculum benefits. A full-precision run with identical adaptation would test that explanation. [Follow-ups to 5FSZ](https://openreview.net/forum?id=rj4obAa7ez&noteId=BjIToPZjXv), [EFdQ](https://openreview.net/forum?id=rj4obAa7ez&noteId=6PsYinv40H), [pUJp](https://openreview.net/forum?id=rj4obAa7ez&noteId=fCQVs9xBry) and [the GR00T update](https://openreview.net/forum?id=rj4obAa7ez&noteId=Eyo2BUbrSx) recap revisions.

## Evidence to keep separate

The [chair](https://openreview.net/forum?id=rj4obAa7ez&noteId=iuMP4JVq5h) credits the new experiments but wants the closest competitors run directly, including BitVLA latency. There are also internal checks worth retaining. [Table 3](https://openreview.net/pdf?id=rj4obAa7ez#page=9) lists 83.3 for the final eggplant result versus 78.3 in Table 1. Only the latter reconciles the four task scores with 52.3%. [Appendix G](https://openreview.net/pdf?id=rj4obAa7ez#page=14) ramps the selected sample fraction upward while [Table 10](https://openreview.net/pdf?id=rj4obAa7ez#page=18) describes the opposite. Report the exact recipe before crediting the curriculum.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [pUJp](https://openreview.net/forum?id=rj4obAa7ez&noteId=UR8nQpv1wG) | 60 | substantive | Requests an operational subspace definition and component measurements alongside editorial fixes. |
| [EFdQ](https://openreview.net/forum?id=rj4obAa7ez&noteId=xhjDE3Ntpy) | 70 | substantive | Distinguishes the diagnosis from its implications for each proposed update rule even after the explanation. |
| [5FSZ](https://openreview.net/forum?id=rj4obAa7ez&noteId=HKCiD3BhUA) | 60 | substantive | Flags the comparison with FP16 and asks for newer policies. No independent control is shown. |

<!-- checked pages=1-21 reviews=all discussion=all -->
