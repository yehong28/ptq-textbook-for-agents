# AuditGym — Can Black-Box Audits Verify the Model Behind an LLM API?

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 13 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=owpMcF7vNT#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=owpMcF7vNT) · [Chair](https://openreview.net/forum?id=owpMcF7vNT&noteId=w8lMFNlQoN) · [Reject](https://openreview.net/forum?id=owpMcF7vNT&noteId=P0MdTuDmP2)

## What is the audit supposed to certify?

AuditGym distinguishes a checkpoint, learned adapters and numerical precision from generation policy and interaction context (pp. 4–5). For the strict promise considered here, a changed response distribution can warrant statistical rejection while leaving model identity intact. Four procedures keep their own evidence requirements across seven intervention families. The 19 checkpoints form a union across experiments. For example, 182 substitutions are directed pairs among fourteen models, sharing references (pp. 14–16). These counts describe tested comparisons, with substantial dependence.

Table 1 (p. 6) contradicts the abstract. The LLMmap verification adaptation detects all ten adapter and 62 quantization changes, while also rejecting three of fourteen unchanged deployments. Generalizing missed changes to every auditor obscures the sensitivity and specificity trade-off. Appendix D’s extracted text loses many individual decision symbols, so this reading uses printed totals.

## A missing diagonal already collected

[UUfy](https://openreview.net/forum?id=owpMcF7vNT&noteId=FNPI6LXPkh) reports running the supplemental tests and checking table arithmetic. The key observation is that Table 21 (p. 25) omits the same-model diagonal even though Appendix B.7 mentions those diagnostics. An always-reject procedure would score perfectly on the substitution rows. [The new controls](https://openreview.net/forum?id=owpMcF7vNT&noteId=PZ8ghhR8Un) yield only one rejection across ten matched same-model comparisons for MET and none for the other three. This rules out that explanation. But aligning AgentProv action extraction reduces bare-to-harness rejections from five of five for both harnesses to two and three respectively. This correction materially narrows Table 7.

UUfy also requests repeat measurements, common artifacts, comparable costs, calibrated abstention, a fix for empty outputs and checks on calibration ties. [The authors](https://openreview.net/forum?id=owpMcF7vNT&noteId=6BvHBdA77Q) trace eight of nine changed MET detections to one model, correct an endpoint without changing its verdict, revise the abstract and report distinct calibration distances in all 23 decoding and watermark banks. The proposed saturation explanation fails there. They report adding offline measurements. The [human label check](https://openreview.net/forum?id=owpMcF7vNT&noteId=fDHAgRjhiw) and matched budgets remain outstanding.

## When the same decision changes meaning

[vPzs](https://openreview.net/forum?id=owpMcF7vNT&noteId=lyjPISytq5) asks how [service quality](https://openreview.net/forum?id=owpMcF7vNT&noteId=GtR615ltE4) differs from identity, what controlled comparison [adds](https://openreview.net/forum?id=owpMcF7vNT&noteId=nvuhjFpl0p) and why AgentProv disagrees with earlier work. [The generic instruction](https://openreview.net/forum?id=owpMcF7vNT&noteId=n60z2SN0I4) produces zero of three rejections, consistent with earlier findings. The broader set produces 37 of 45. [XdnF](https://openreview.net/forum?id=owpMcF7vNT&noteId=V0qYb2eUZH) asks for matched observations and common quantized targets. The [component study](https://openreview.net/forum?id=owpMcF7vNT&noteId=2ymSfAKS8G) identifies effects of instructions and tool interfaces separately from execution feedback. [KBF is added](https://openreview.net/forum?id=owpMcF7vNT&noteId=aba0OXPatd), but four-bit artifacts still differ between auditors. Counts with different valid-decision coverage need separate denominators.

[Jad6](https://openreview.net/forum?id=owpMcF7vNT&noteId=xcz3uu9Oe0) questions identifiability. As the [authors explain](https://openreview.net/forum?id=owpMcF7vNT&noteId=BEyZ9BdoAQ), a larger nuisance shift can affect different features. Equal observable distributions would preclude identification. [EJ2p](https://openreview.net/forum?id=owpMcF7vNT&noteId=MncrJHlkoU) asks what differs from [source attribution](https://openreview.net/forum?id=owpMcF7vNT&noteId=IcQqLeRdBF) when a service [explicitly permits quantization](https://openreview.net/forum?id=owpMcF7vNT&noteId=R0u3yq58VY). The same rejection then becomes undesirable. [EJ2p upgrades](https://openreview.net/forum?id=owpMcF7vNT&noteId=yycSJyh5FQ).

The [chair rejects](https://openreview.net/forum?id=owpMcF7vNT&noteId=w8lMFNlQoN) while crediting the controls. To choose an auditor, compare detection at the same false-rejection rate and evidence budget. [Seven-method revisions](https://openreview.net/forum?id=owpMcF7vNT&noteId=EAN9vzhfe8) and supplemental test runs are discussion reports, outside the four-method manuscript examined here. Page 10 discloses author AI assistance with drafting, literature search, implementation, debugging and experimental judging.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [UUfy](https://openreview.net/forum?id=owpMcF7vNT&noteId=FNPI6LXPkh) | 80 | substantive | Reports running the supplement, independently recalculates common denominators and identifies collected but unreported controls. One calibration concern is ruled out. Execution is self-reported. |
| [vPzs](https://openreview.net/forum?id=owpMcF7vNT&noteId=lyjPISytq5) | 70 | substantive | Connects service guarantees to user utility and identifies a discrepancy with earlier AgentProv results. No follow-up weighs the changed instruction mix. |
| [XdnF](https://openreview.net/forum?id=owpMcF7vNT&noteId=V0qYb2eUZH) | 70 | substantive | Distinguishes changes to the observation mechanism from changes in execution and asks for matched target artifacts. Comparative ranking remains unresolved. |
| [Jad6](https://openreview.net/forum?id=owpMcF7vNT&noteId=xcz3uu9Oe0) | 60 | mixed | Identifies an important separability question but infers impossibility from relative shift size without establishing overlap. |
| [EJ2p](https://openreview.net/forum?id=owpMcF7vNT&noteId=MncrJHlkoU) | 70 | substantive | Uses the permitted-quantization counterexample and updates specifically on the revised contract and benchmark positioning. Does not address cost matching. |

<!-- checked pages=1-25 reviews=all discussion=all -->
