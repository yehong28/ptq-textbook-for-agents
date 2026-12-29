# EmbTracker — Traceable Black-box Watermarking for Federated Language Models

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=nSsaEp75xm#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=nSsaEp75xm) · [Chair](https://openreview.net/forum?id=nSsaEp75xm&noteId=XzjFq48ihl) · [Reject](https://openreview.net/forum?id=nSsaEp75xm&noteId=CBGK06Nsvy)

## The experiment scores a response. The claim names a client.

EmbTracker aims to identify one client’s distributed model using only observed outputs. It reuses a server-learned mark across personalized model copies, avoiding separate training for each client. The intended use involves an honest server, noncolluding clients and parameter-efficient updates that leave the marked component fixed (pp. 3–5). Training over 20 rounds with ten clients takes about 1.49 hours versus 0.81 without marking (Appendix C.5, p. 19). Its efficiency claim concerns scaling relative to separate training.

Table 2 (p. 7) reports 95.20–100% verification across 22 task and partition settings. Clean-task changes stay within two points in 19 settings. This measures how often a query receives the designated response. Equation 6 (p. 6) attributes a model only if exactly one client clears a threshold. The verification interval in Figure 3 compares the assigned response with the **average** alternative, on two datasets. Even if only one competing identity ever clears the threshold, that competitor alone forces abstention. A tiny average could coexist with abstention on every case.

## What the reviewers would need to trust an attribution

[THFT](https://openreview.net/forum?id=nSsaEp75xm&noteId=mYt4e14QtA) asks for the threshold, strongest competing response and risk of any wrongful accusation on independently trained models. The 0.85 parameter on p. 6 belongs to FedTracker, a different method. THFT also separates the scope of the marked artifact from the utility of a separately distributed adapter and explicitly treats the concern as untested.

[o1e1](https://openreview.net/forum?id=nSsaEp75xm&noteId=FKth0OrkeB) asks about broader training regimes, collusion, accidental responses in ordinary generation, registration choices, client count and ambiguous claims. Appendix B tests one alternative registration policy. Figures 9–10 extend to 50 clients while reducing examples per client, still reporting response rates. Table 10 (p. 19) shows two coexisting claims with response rates 98.43% and 99.67%. The authors propose timestamp precedence. That external policy and Equation 6 answer different questions. The experiment does not establish a collision between two registered clients of the same federation.

[GzPe](https://openreview.net/forum?id=nSsaEp75xm&noteId=iCv14IIOBE) questions real-world motivation and novelty over existing components. The review independently identifies the gap between the artifact whose provenance matters and the complete model evaluated, and calls for correct and false attribution rates. Table 1 (p. 2) helps locate the distinctive combination of capabilities, although comparing fingerprint similarity to query success cannot rank identification reliability.

The [chair](https://openreview.net/forum?id=nSsaEp75xm&noteId=XzjFq48ihl) credits additional attribution and collusion results while retaining concerns about provenance scope and novelty. The [decision is rejection](https://openreview.net/forum?id=nSsaEp75xm&noteId=CBGK06Nsvy). Neither archived note source includes the reported rebuttal, so its measurements cannot be checked. A defensible evaluation would report correct assignments, wrong assignments, ambiguous matches and no matches separately for known and unrelated models. This distinction transfers to any selective classifier with many competing labels. Page 10 discloses author AI assistance with language and organization.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [THFT](https://openreview.net/forum?id=nSsaEp75xm&noteId=mYt4e14QtA) | 70 | substantive | Distinguishes average leakage from the maximum implied by the rule and asks for an innocent-model null. Appropriately labels the artifact concern untested. |
| [o1e1](https://openreview.net/forum?id=nSsaEp75xm&noteId=FKth0OrkeB) | 60 | substantive | Connects the coexistence result to ambiguity and asks about spontaneous responses. Some requests partially overlap with the registry and scaling appendices. |
| [GzPe](https://openreview.net/forum?id=nSsaEp75xm&noteId=iCv14IIOBE) | 60 | substantive | Locates the artifact mismatch and calls for identity-level errors. The novelty concern offers little comparison with the closest competing method. |

<!-- checked pages=1-19 reviews=all discussion=all -->
