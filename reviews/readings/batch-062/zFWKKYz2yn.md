# Stability Analysis of Various Symbolic Rule Extraction Methods from Recurrent Neural Network

Coverage | Paper: pp. 1–18, all extracted text including references, including Appendices A–D. Several pages expose figure captions only. Separate supplementary results mentioned on p. 14 were unavailable | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2024 manuscript · zFWKKYz2yn](https://openreview.net/pdf?id=zFWKKYz2yn) · [Reject](https://openreview.net/forum?id=zFWKKYz2yn&noteId=OxLk8OCF6y)

## Is the student faithful to the teacher or to the target?

Quantization here clusters recurrent states into deterministic automaton states. [Section 3, pp. 3–4](https://openreview.net/pdf?id=zFWKKYz2yn#page=4) collects hidden trajectories from four architectures, builds and minimizes automata, and chooses the best of five cluster counts by validation. L-star queries the RNN as an oracle. [Section 4, pp. 5–6](https://openreview.net/pdf?id=zFWKKYz2yn#page=5) includes a valuable stress test. Stop training just above 85% validation on Tomita grammars and ask whether either procedure still recovers the intended rules. An extracted machine could reproduce every mistake of this imperfect teacher or denoise the teacher toward the grammar. These are distinct successes.

[Figures 3–5 and commentary, p. 7](https://openreview.net/pdf?id=zFWKKYz2yn#page=7) report that Tomita-5 has a four-state target and L-star sometimes exceeds 200 states even where accuracy looks competitive. [Section 5, p. 8](https://openreview.net/pdf?id=zFWKKYz2yn#page=8) says the best neural recognizer on Dyck can be GRU while O2RNN produces better extracted machines. This is an interesting change in ranking. Do not rely on exact aggregate counts. [The abstract](https://openreview.net/pdf?id=zFWKKYz2yn#page=1) says 3,600 networks and 18,000 clustered automata, while pp. 4 and [14](https://openreview.net/pdf?id=zFWKKYz2yn#page=14) use 3,200 networks with two Dyck tasks in the budget versus four in Table 3.

## What the reports uncovered

* [AfSv](https://openreview.net/forum?id=zFWKKYz2yn&noteId=a3Op6jhlsv) rated 8, praising systematic coverage and requesting formal precision. The [revision response](https://openreview.net/forum?id=zFWKKYz2yn&noteId=9ujHsKkpqE) names the stability analysis, questions, L-star appendix and conclusion. [Appendix B, p. 13](https://openreview.net/pdf?id=zFWKKYz2yn#page=13) gives the ideal oracle process. An imperfect classifier can still supply consistent membership answers for *its own* language, so incomplete training alone does not diagnose why query extraction failed.
* [nZtd](https://openreview.net/forum?id=zFWKKYz2yn&noteId=I1qFXXjYvy) explicitly withheld judgment on novelty at confidence 1 and asked if stability simply meant score variance. The [overview](https://openreview.net/forum?id=zFWKKYz2yn&noteId=JQIEE4Tnhu) and [reply](https://openreview.net/forum?id=zFWKKYz2yn&noteId=yDH9LFVPd7) motivate verification and introduce fixed-point estimators. Yet [Definitions 3.3–3.5, p. 4](https://openreview.net/pdf?id=zFWKKYz2yn#page=4) do not bridge to the reported statistic. A continuous self-map such as x ↦ 1 − x on the unit interval has a fixed point while most iterations oscillate. Low variance across ten training seeds also allows every run to reproduce the same wrong rule.
* [17Qn](https://openreview.net/forum?id=zFWKKYz2yn&noteId=7F5zwLPM4a) identified missing links between estimator symbols, why fewer states should be better and relevance beyond these RNNs. The [scope defense](https://openreview.net/forum?id=zFWKKYz2yn&noteId=Kc37w3qkn7) gives interpretability applications. The [notation and state-count reply](https://openreview.net/forum?id=zFWKKYz2yn&noteId=hxlTjQoD12) correctly shifts toward closeness to minimal size, then wrongly treats equivalence of two supplied DFAs as NP-complete. The cited [reference list](https://openreview.net/forum?id=zFWKKYz2yn&noteId=OgfkbJZdWx) instead names a minimal distinguishing problem. Traverse reachable pairs of states from the two initial states and look for a pair disagreeing on acceptance. This directly checks Tomita equivalence and yields a counterexample if it fails.

The [chair](https://openreview.net/forum?id=zFWKKYz2yn&noteId=Gxx6ElWIKM) emphasized scope, novelty and theoretical grounding in the [rejection](https://openreview.net/forum?id=zFWKKYz2yn&noteId=OxLk8OCF6y). It reads reviewer silence as evidence of failed persuasion after the [revision](https://openreview.net/forum?id=zFWKKYz2yn&noteId=Wu4B0WCNCh). No follow-up confirms that inference. Keep the partial-training test. Add agreement with teacher, exact agreement with target where available, and complexity conditional on agreement. Repeat extractions with the same trained model before attributing variation to the extractor. For bounded Dyck tests specify the depth or length domain of the comparison.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer AfSv](https://openreview.net/forum?id=zFWKKYz2yn&noteId=a3Op6jhlsv) | 50 | superficial | Praises the sweep and asks for precision without identifying which assumption or result to test. |
| [Reviewer nZtd](https://openreview.net/forum?id=zFWKKYz2yn&noteId=I1qFXXjYvy) | 60 | substantive | Explicitly limits expertise yet isolates the gap between score variance and stability. Does not develop a competing measure. |
| [Reviewer 17Qn](https://openreview.net/forum?id=zFWKKYz2yn&noteId=7F5zwLPM4a) | 70 | substantive | Traces incompatible estimator notation and challenges the preference for fewer states. Leaves the precise test of equivalence unstated. |

Additional thread records · [Authors 11](https://openreview.net/forum?id=zFWKKYz2yn&noteId=HmnkrJa2tm) · [Authors 12](https://openreview.net/forum?id=zFWKKYz2yn&noteId=EJjg5JMF46) · [Authors 13](https://openreview.net/forum?id=zFWKKYz2yn&noteId=1XE08bX6TF)

<!-- checked pages=1-18 reviews=all discussion=all -->
