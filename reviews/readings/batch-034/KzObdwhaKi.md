# Locating and steering intonational tunes in hierarchical text-to-speech synthesis

Coverage | Paper: pp. 1–39, all extracted text including references, through Appendix I. Revised listening study, crossed runs and S2 corrections are reported in the discussion | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · KzObdwhaKi](https://openreview.net/pdf?id=KzObdwhaKi) · [Reject](https://openreview.net/forum?id=KzObdwhaKi&noteId=zQ0KzIe9IB)

## The computation and the intervention

Where does the difference between a question and an assertion enter synthesized speech? On each frame CSM and Fish Audio S2 use a backbone state to sample the first audio code. A depth model takes that code and state to sample the rest. In [§§3–4 and Table 1](https://openreview.net/pdf?id=KzObdwhaKi#page=5), 90 pairs per system match speaker, sentence and iteration while varying punctuation. Rerun the depth model replacing either input. Swapping the state transfers 0.98 and 0.91 of the mean acoustic contrast, compared with 0.01 and 0.11 for the first code. A fresh draw with neither input replaced gives near-zero displacement despite changing most sampled codes. [Table 4](https://openreview.net/pdf?id=KzObdwhaKi#page=23) adds a positive control. In CSM, moving a different word correctly requires both inputs.

The practical test edits the backbone state on the last word after a first pass locates it. [Figure 3](https://openreview.net/pdf?id=KzObdwhaKi#page=8) and [Appendix F](https://openreview.net/pdf?id=KzObdwhaKi#page=29) separate crossing a pitch threshold from matching the full intended contour. At selected strengths 56–72% cross the threshold, while only 11% and 1% of upward edits land in the intended rising class and 2% and 0% of downward edits in the intended falling group. [Appendix G](https://openreview.net/pdf?id=KzObdwhaKi#page=33) exposes a subtler failure. A forced-choice probe labels 85–89% of recordings with too little voicing as a common assertion shape. A collapsed voice could count as success.

## The discussion changes the explanation

- [6xgJ](https://openreview.net/forum?id=KzObdwhaKi&noteId=W5jkxH2gkt) distinguishes a weak intervention from absence of information, asks for a sentence holdout covering strength selection too, direct pitch editing, paired examples and listening evidence. [The authors](https://openreview.net/forum?id=KzObdwhaKi&noteId=Q4GYF7Vc1z) restrict inference to these trained systems, cannot separate codec, architecture and training, and report refitting on two sentences before testing the third. The new rates refer to revised experiments. They decline the explicit pitch baseline, so practical superiority remains open.
- [c9AE](https://openreview.net/forum?id=KzObdwhaKi&noteId=3jvY50IBSf) identifies two simultaneous changes in the voice-quality comparison and traces two implementation issues to [pp. 24](https://openreview.net/pdf?id=KzObdwhaKi#page=24) and [28](https://openreview.net/pdf?id=KzObdwhaKi#page=28). [The authors cross both vector sources with both procedures](https://openreview.net/forum?id=KzObdwhaKi&noteId=XnoxlTjgfb). In-loop harmonicity spans 16.1–17.6 dB versus 12.7–14.9 offline. Sources differ by at most 0.8 dB at fixed procedure. They withdraw the explanation invoking vector provenance. Match pitch displacement too before claiming a universal advantage. They correct 21.0 to 21.53 Hz, identify first-call rounding in TorchScript and report 360/360 exact no-edit replays. Four appendix results retain old data.
- [CptS](https://openreview.net/forum?id=KzObdwhaKi&noteId=Ak4hcpY8UI) makes the category miss rates central, challenges the alignment dependency, clarity, limited materials and missing listener judgments. [The reply](https://openreview.net/forum?id=KzObdwhaKi&noteId=EcZ5fFo1yj) accepts a mechanistic scope, credits punctuation for practical binary control and introduces time-varying edits reaching the desired rising class 33% and 44% of the time. Per-direction intervals remain pending. [The general response](https://openreview.net/forum?id=KzObdwhaKi&noteId=PHbVLK5Aau) reports 35 listeners with 60 trials each. Hearing a question changes markedly, but the judgments measure question perception and distortion, leaving fine category recognition open.
- [VzrT](https://openreview.net/forum?id=KzObdwhaKi&noteId=Ro9dPM2XYu) presses for control baselines, more diverse material, readability and intervention sweeps. [The response](https://openreview.net/forum?id=KzObdwhaKi&noteId=3cwNgetews), [duplicated here](https://openreview.net/forum?id=KzObdwhaKi&noteId=KnRwlFcPEb), compares demonstrations, tags and lexical context and shows that a nearest-class win can be a large overshoot relative to human exemplars. The advertised 18 directed contrasts need enumeration since five classes permit 20 ordered nonidentity pairs. [VzrT](https://openreview.net/forum?id=KzObdwhaKi&noteId=d3vfY5BrMA) credits the revisions while retaining the score. [The chair](https://openreview.net/forum?id=KzObdwhaKi&noteId=n9SrTJa3or) accepts the observations and rejects on reliability and scope.

## A test to keep

Cross calibration source with execution mode before explaining a PTQ gain. Compare no-change replay, fresh stochastic sampling, one-input replacement and joint replacement. Record failed generations separately. These experiments isolated a route and overturned a causal story even though reliable selection of specific contours stayed elusive.

[The manuscript disclosure](https://openreview.net/pdf?id=KzObdwhaKi#page=10) includes AI support for hypotheses, methods, statistics, experiments, interpretation, coding, figures, writing and literature. It lists translation as inapplicable.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 6xgJ](https://openreview.net/forum?id=KzObdwhaKi&noteId=W5jkxH2gkt) | 70 | substantive | Separates lack of causal effect from lack of information and specifies matched pitch magnitude and a holdout that excludes dose tuning. No independent reanalysis. |
| [Reviewer c9AE](https://openreview.net/forum?id=KzObdwhaKi&noteId=3jvY50IBSf) | 70 | substantive | Links two distant appendix anomalies and proposes the exact factorial design that changes the explanation. The author reruns supply the verification. |
| [Reviewer CptS](https://openreview.net/forum?id=KzObdwhaKi&noteId=Ak4hcpY8UI) | 70 | substantive | Reconstructs all four contour hit rates and connects the location of the measurement to an off-by-one-frame risk. No independent listening data. |
| [Reviewer VzrT](https://openreview.net/forum?id=KzObdwhaKi&noteId=Ro9dPM2XYu) | 60 | mixed | Returns after revision to weigh the continuing category failures. Some requested prompt controls and strength sweeps already appear in the appendices. |

<!-- checked pages=1-39 reviews=all discussion=all -->
