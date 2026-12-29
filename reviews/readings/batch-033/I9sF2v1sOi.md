# SuBitKV — Sub-Bit KV Cache Compression for Autoregressive Video Generation

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 18 author replies and 6 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=I9sF2v1sOi#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=I9sF2v1sOi) · [Chair](https://openreview.net/forum?id=I9sF2v1sOi&noteId=Z4zNWQMC7q) · [Reject](https://openreview.net/forum?id=I9sF2v1sOi&noteId=jtmvplzovI)

## When does preserving history preserve the scene?

SuBitKV compresses complete key and value vectors before positional encoding. It stores indices into residual vector quantization dictionaries fitted offline by layer, head and tensor. Depth stops after repeated small MSE reductions, within 4–16 stages. Additional precision comes from removable prefixes of residual codes. Only keys undergo spatial centering and signed Hadamard mixing. An offline schedule reduces precision as more chunks arrive (pp. 3–6, 12–13). Every admitted chunk retains a nonzero base. The guarantee is bounded by the planning horizon.

The most informative control is Figure 6a (p. 8). Under nearly identical storage, adding the base lowers Wan LPIPS from 0.344 to 0.276. The headline Q = 0.2 represents a refinement allowance. Its measured 21.42× compression corresponds to 0.747 bits per original element, including cache workspace. Four VBench dimensions stay close to BF16 across 973 examples, while PSNR is 18.32 dB and delayed temporal warping error on ten videos rises 12.1% (Table 1, p. 7). These measure different failure modes.

## What the reviewers changed

[oyAn](https://openreview.net/forum?id=I9sF2v1sOi&noteId=SpHuU5OY24) asks whether old information remains useful on camera revisits at equal peak memory. After [identifying the causal checkpoint](https://openreview.net/forum?id=I9sF2v1sOi&noteId=HsrMYCe6RT), the authors compare [four-chunk eviction](https://openreview.net/forum?id=I9sF2v1sOi&noteId=HljuLkYjLz) and [tighter budgets](https://openreview.net/forum?id=I9sF2v1sOi&noteId=B6i4lWWn8K) on ten scene/seed pairs across three gaps. Q = 2 at 1.952 GiB beats uniform two-chunk BF16 at 2.417 GiB across four metrics. Yet the reply uses packed cache sizes and whole-sequence fidelity, with DINO for revisits. The requested anchor-plus-recent test and matched peak comparison remain open.

[ZKtK](https://openreview.net/forum?id=I9sF2v1sOi&noteId=LjmNohosUx) also challenges the [backbone](https://openreview.net/forum?id=I9sF2v1sOi&noteId=DEw5eUCwKd) and [motivation](https://openreview.net/forum?id=I9sF2v1sOi&noteId=oGp2POrRcj). The authors use a WorldPlay autoregressively distilled Wan checkpoint without further generator training. After [two](https://openreview.net/forum?id=I9sF2v1sOi&noteId=El5imLJ3nB) [objections](https://openreview.net/forum?id=I9sF2v1sOi&noteId=bgHYrVv40t), they [update the settings](https://openreview.net/forum?id=I9sF2v1sOi&noteId=ULH18bOKcZ) and [narrow the scope](https://openreview.net/forum?id=I9sF2v1sOi&noteId=Z2mWAr0rZ9). The reviewer [notices](https://openreview.net/forum?id=I9sF2v1sOi&noteId=5okD522rTJ) that the [first comparison](https://openreview.net/forum?id=I9sF2v1sOi&noteId=8Id4VP7eGH) uses Q = 4, outside the advertised sub-bit regime. At a three-chunk gap the [expanded results](https://openreview.net/forum?id=I9sF2v1sOi&noteId=5PfBlrviUe) give DINO 0.6591 for Q = 0.2 and 0.5508 for Q = 0, versus 0.7368 for full BF16.

The reviewer [presses for videos](https://openreview.net/forum?id=I9sF2v1sOi&noteId=M3YCxYz1U1) after the [quality reply](https://openreview.net/forum?id=I9sF2v1sOi&noteId=w9u5s0kEqv) and questions [flow estimation](https://openreview.net/forum?id=I9sF2v1sOi&noteId=rdTH6eZxrD) after [figure clarifications](https://openreview.net/forum?id=I9sF2v1sOi&noteId=o9vAJS8xLR). The authors explain the [proxy’s limits](https://openreview.net/forum?id=I9sF2v1sOi&noteId=Rv9BxbSrY7) and [upload clips](https://openreview.net/forum?id=I9sF2v1sOi&noteId=MBIpFJaKpU). [ZKtK retains 2](https://openreview.net/forum?id=I9sF2v1sOi&noteId=JqbrZjs97s), reporting a rider disappearing around eight seconds and prompt 09 diverging around nine. The [revised materials](https://openreview.net/forum?id=I9sF2v1sOi&noteId=f6eoe6D07S) and clips were unavailable for independent inspection.

[wMLT](https://openreview.net/forum?id=I9sF2v1sOi&noteId=mrkzx86ojv) questions additive distortion, irreversible truncation, depth and memory. [Ten-scene replay](https://openreview.net/forum?id=I9sF2v1sOi&noteId=GhICwRdzfW) underestimates joint distortion by about 9% at two refinement bits. [Adaptive depth](https://openreview.net/forum?id=I9sF2v1sOi&noteId=HvsKPbWayh) reduces attention-output NMSE from 0.07323 to 0.06293 against fixed depths. The [irreversibility](https://openreview.net/forum?id=I9sF2v1sOi&noteId=UeDhMenFXN) and [finite base bound](https://openreview.net/forum?id=I9sF2v1sOi&noteId=TUxRKCLRse) remain constraints. Replay on identical BF16 states cannot test cumulative drift.

## Test at the promised rate and time

The [chair](https://openreview.net/forum?id=I9sF2v1sOi&noteId=Z4zNWQMC7q) credits the milder budgets before [rejection](https://openreview.net/forum?id=I9sF2v1sOi&noteId=jtmvplzovI). Track identity survival by elapsed time and revisit gap, at the claimed sub-bit rate, alongside overall quality. Report the fraction of prompts with late failures. Two clips identify a failure mode without estimating its frequency.

Authors disclose AI help with drafting, presentation and research feedback (p. 10). ZKtK mentions reviewer AI-use notifications in the final note without identifying anyone’s usage or scope.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ZKtK](https://openreview.net/forum?id=I9sF2v1sOi&noteId=LjmNohosUx) | 80 | substantive | Spots that the first eviction test misses the sub-bit claim and checks the later clips at specific timestamps. The initial soft-eviction characterization overlooks the persistent base. AI notifications do not establish who used assistance. |
| [wMLT](https://openreview.net/forum?id=I9sF2v1sOi&noteId=mrkzx86ojv) | 70 | substantive | Distinguishes additive distortion from interacting cache errors and variable base sizes from a fixed schedule. The resulting checks are local to replay states. |
| [oyAn](https://openreview.net/forum?id=I9sF2v1sOi&noteId=SpHuU5OY24) | 70 | substantive | Identifies the closest matched-storage control and designs a revisit-gap intervention to test long-range utility. The response changes the peak-memory criterion. |

<!-- checked pages=1-20 reviews=all discussion=all -->
