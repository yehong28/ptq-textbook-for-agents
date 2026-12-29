# Broken on Arrival: Non-Functional Quantized LLM Artifacts in Public Model Registries and How to Catch Them

- **Author:** Aditi Patodiya (single author), Independent Researcher (p.1)
- **Venue/date:** arXiv:2609.05881v3 [cs.SE], 29 Oct 2026. Footnote p.1: submitted to the IEEE for possible publication (not stated as accepted). IEEE two-column style.
- **Source read:** `ptq/inbox/text/BrokenOnArrival.txt` (page-marked text of `ptq/inbox/pdf/BrokenOnArrival.pdf`)
- **Title check:** title on page 1 matches the filename. Note the v1 title was different ("Silently defective LLM artifacts ...", ref [9]); v3 retracts v1's diagnosis.
- **Read coverage:** all 11 PDF pages (pp.1-9 main text, pp.9-11 references). The paper has **no appendices**. Figures were read only through captions and the numbers that survived text extraction (see "Extraction caveats").
- **Nature of paper:** an empirical software-engineering audit (cs.SE), not a PTQ algorithm paper. It contains **no equations, no derivations and no new quantization method**. Its relevance to a PTQ survey is as field evidence on calibration sensitivity at 2-3 bits in the llama.cpp/GGUF ecosystem.

## Core problem

Quantized GGUF files in public registries (Ollama official library, Hugging Face community repos) are published with no documented functional test. Question: how many are non-functional, and is the cause the file (corruption/defective conversion), the recipe (uncalibrated low-bit k-quant), the model, the chat template, or the backend? (RQ1-RQ4, pp.1-2.)

Headline: 7 of 305 eligible official Ollama tags (2.3%) are non-functional; the 5 that were rebuilt are **exact, uncalibrated llama.cpp quantizations** of the released weights (tensor-for-tensor identical to the author's own plain rebuild), so not corrupted. Adding an importance matrix (imatrix) with weights, toolchain and tensor mix held fixed takes Qwen2.5-Coder-3B from 0 to 76-113 of 164 HumanEval+ tasks at three of four failing levels (abstract p.1; Fig. 3 p.6).

## Mathematics

None in the paper. The only quantitative definitions are procedural:

- Repetition score (p.4): $r = 6 \cdot \dfrac{\max_g \mathrm{count}(g)}{N_{\text{words}}}$ over word 6-grams $g$; can exceed 1.
- Prompt echo (p.4): fraction of trimmed prompt lines longer than 12 characters that appear verbatim in the output.
- Perplexity ratio pre-check (p.7): flag if $\mathrm{PPL}_{\text{quant}} / \mathrm{PPL}_{\text{fp16}}$ exceeds a threshold; range 10-25x proposed, chosen after seeing the data.
- Subset-size scaling of the suspect cap (p.8): $2k/15$ for a $k$-task subset.

The paper's verbal description of the imatrix (Sec. II-A, p.2): it "holds activation statistics from a calibration text", which llama.cpp uses to weight the rounding error when choosing block scales. [FROM MEMORY] In llama.cpp this is, per block, a weighted least-squares scale search of the form $\min_{s,\,q} \sum_i w_i (x_i - s\,q_i)^2$ with $w_i$ derived from mean squared input activations of column $i$ (a diagonal-Hessian proxy, i.e. the diagonal of $X^\top X$ rather than GPTQ's full Hessian). The paper does not state this formula.

Important confound stated by the paper (p.6): in llama.cpp, supplying an imatrix **also switches Q2_K and Q3_K to a weighted scale search**, so the comparison "isolates the imatrix as a whole, not the calibration text alone".

## Procedure (pseudocode, from Sec. III and Sec. V)

```
# Screen construction (III-B, p.3)
tuning = 24 Qwen2.5-Coder configs (0.5B-7B, 2-bit..fp16); 23 healthy, 1 known failure (3B q3_K_M)
pool   = HumanEval+ tasks solved by all 23 healthy configs      # 39 tasks
suite  = first 15 of pool in lexicographic task-id order

# Stage 1
flag(tag) if passes(tag, suite) < 9

# Stage 2: group baseline = median score of same model variant at q6_K, q8_0 or fp16
healthy       if score >= 0.6 * baseline
suspect       if score <= 2 and baseline >= 8
low_baseline  if score < 0.6*baseline and baseline < 8
degraded      otherwise below 0.6*baseline
no_baseline   if no high-precision tag within the 8 GB frame
non_functional = suspect AND solves < 10% of 164 HumanEval+ tasks

# Attribution by recipe-matched rebuild (III-C, p.3)
plain = quantize(original checkpoint, same level, no imatrix)   # "referee"
compare tensors(suspect, plain): type, shape, bytes; ignore metadata and tensor order
file_defect        if suspect <= 2/15 and plain >= 5 and plain - suspect >= 4
collapse           if plain fails comparably
calibration_rescued if calibrated(same weights, level, commit, type mix) >= 5 and >= plain + 4

# Proposed registry gate (Sec. V, p.8)
1. if fp16 exists: flag if WikiText-2 PPL is many times fp16 PPL (threshold untuned)
2. run 15-task suite; publish if >= 9 and pre-check clean
3. flagged non-suspect: run 164 tasks, publish iff 17 distinct tasks solved (early stop at 17)
4. suspect: rebuild plain, compare tensors; build calibrated version, re-gate; withhold level if it fails;
   record recipe and calibration input in metadata
```

## Setup (Table II, p.4)

- Generation: Ollama 0.32.6 (bundled llama.cpp 96278e3). Rebuilds: llama.cpp v0.7.0 (620d222) on CPU.
- Checkpoints: Qwen2.5-Coder-3B/1.5B/0.5B-Instruct, Phi-3.5-mini-instruct, pinned revisions.
- Backends: RTX 4090 CUDA (census, reruns); Apple M2 Metal (replication, 15-task suite only).
- Decoding: greedy, seed 42, context 2,048, max 768 new tokens. Scoring: EvalPlus 0.3.1, HumanEval+ plus-tests, serial.
- Sampling frame (III-A, p.3): 305 official Ollama tags (291 quantized, 14 fp16), 35 model variants, 15 model lines (8 code-specialized, 7 general instruct), files <= 8 GB; plus 22 HF community files at Q2_K-Q4_K_M from 12 repos. Inventory 10 Aug 2026, census 12 Aug 2026.

## Calibration setup and calibration-sensitivity evidence

- **Calibration data (Table II, p.4):** imatrix from **100 chunks of 512 tokens of WikiText-2 train**, or the same from **1.5 MB of Python source from the llama.cpp repository**.
- No sweep over number of samples or sequence length. Sensitivity evidence is (a) calibrated vs uncalibrated, and (b) WikiText vs code calibration text.
- **Calibrated vs uncalibrated, Qwen2.5-Coder-3B, HumanEval+ /164 (Fig. 3 p.6, text p.5):** plain = 0 at all four levels.
  - Q2_K: 0 -> 106 (WikiText) / 113 (code); bartowski 104; Qwen AWQ file 102.
  - Q3_K_S: 0 -> 13 / 25 [assignment of 13 and 25 to WikiText/code inferred from figure order], bartowski 30; text says "13-30 of 164" under every calibration. Rescue rule not met.
  - Q3_K_M: 0 -> 76 / 89; bartowski 81; Qwen AWQ 125.
  - Q3_K_L: 0 -> 80 / 86; bartowski 77.
  - Registry 4-bit tag q4_K_M: 132 (Qwen), 74 (phi3.5) (p.5).
- **WikiText vs code calibration (p.6):** same verdicts, perplexity within 4%, "yet the code matrix solves 6 to 13 more tasks at each Qwen level". So calibration domain matters for task score while being invisible in WikiText perplexity.
- **phi3.5-mini Q2_K (p.5, Fig. 3):** plain at registry mix 0/164; plain at current llama.cpp mix 21/164 (32 `attn_qkv` tensors at Q3_K instead of Q2_K, 3.16 vs 2.96 bpw); + WikiText imatrix 37/164 (exact McNemar p = 0.007). bartowski's calibrated file at the registry mix: 34. Code-imatrix build scored only on the 15-task suite (8/15).
- phi3.5 at Q3_K_S and Q3_K_M (work without calibration): imatrix gains 35 -> 46 (p = 0.07) and 61 -> 76 (p = 0.004), labelled exploratory (p.5).
- **Table VII (p.7), WikiText-2 test perplexity, 20 chunks of 512 tokens:**

| Build | Qwen2.5-Coder-3B | phi3.5-mini |
|---|---|---|
| fp16 | 11.5 | 6.9 |
| Library q4_K_M | 12.1 | 7.2 |
| Library q2_K | 66,391 | 184.1 |
| Library q3_K_S, _M, _L | 920, 333, 373 | - |
| Plain rebuild Q2_K, current mix | = library | 12.3 |
| Own imatrix Q2_K (W / C) | 14.4 / 14.9 | 10.4 / 10.5 |
| Own imatrix Q3_K_S (W / C) | 214 / 217 | 8.9 / 8.8 |
| Own imatrix Q3_K_M (W / C) | 72.7 / 70.8 | 7.7 / 7.7 |

  Caveat stated in the caption: W is calibrated on the training split of the evaluation corpus. Positive control (p.5): Q8_0 rebuild perplexity 11.60 vs fp16 11.55.

## 2 vs 3 vs 4 bits

- All seven suspects lie among the 48 tags at q2_K to q3_K_L in models of at most 4B parameters (14.6% of that subgroup, described post hoc); none of the other 257 tags is a suspect (p.4).
- **Non-monotone in bit width after calibration (pp.5-6):** calibrated Qwen-3B Q2_K has about 1.3x fp16 perplexity and solves 106-113; calibrated Q3_K_M and Q3_K_L keep about 6x fp16 perplexity and solve fewer (76-89, 80-86). Calibrated Q3_K_S is worst (PPL 214/217, i.e. 18.6x and 18.8x fp16; 13-30 tasks). "We have not identified the cause of this remaining gap in the Q3_K builds." So in this family a calibrated 2-bit mix beats calibrated 3-bit mixes.
- Uncalibrated: Qwen-3B library PPL 66,391 at q2_K vs 920/333/373 at q3_K_S/M/L, all 0/164 (Table VII). The five measured non-functional builds have 27 to 5,700 times fp16 perplexity; 4-bit tags stay within about 5% (4.2% and 5.1%) (p.7).
- 4-bit works uncalibrated: the registry's uncalibrated 3B q4_0 tag, about the size of the failing q3_K_L tag (1.8 vs 1.7 GB), scores 15/15, so "bit budget does not explain the 3B failure" (p.6). Plain Q4_K_M rebuild: 15/15 and 129/164; plain Q6_K: 15/15 (p.5).
- **Model-size interaction, Table VI (p.7), 15-task passes as library / plain / WikiText imatrix:**

| Level | 1.5B | 3B |
|---|---|---|
| q2_K | 13 / 13 / 12 | 0 / 0 / 15 |
| q3_K_S | 15 / 15 / 14 | 0 / 0 / 2 |
| q3_K_M | 15 / 15 / 15 | 0 / 0 / 9 |
| q3_K_L | 15 / 15 / 14 | 0 / 0 / 7 |

  The same uncalibrated recipe is functional at 1.5B and fails at 3B. But 1.5B q2_K is degraded: 10 of the 49 audit tasks vs 28 for q4_0 (p.6).
- **Nominal vs effective bits (p.6):** Qwen2.5-Coder-0.5B's 896-wide rows cannot hold 256-weight k-quant blocks, so 96-144 of 169 weight matrices fall back to 4-bit types (IQ4_NL in the library, Q4_0 in the rebuild); its "q2_K" and "q3_K" files run at 5.4-5.9 bpw. A level name such as q3_K_M names a tensor-type mix, not a bit width (p.2).

## Cross-layer / cross-block error, error propagation

Not studied. No per-layer error measurements, no propagation analysis. The only layer-specific evidence is the phi3.5 tensor mix: moving the 32 `attn_qkv` tensors from Q2_K to Q3_K (2.96 -> 3.16 bpw) lifts the uncalibrated build from 0 to 21 of 164 and PPL from 184.1 to 12.3 (p.5, Table VII), i.e. the fused attention QKV projections are the sensitive tensors at 2 bits in that model. The 3B-vs-1.5B collapse and the Q3_K anomaly are left unexplained mechanistically.

## Other empirical numbers

- Table III (p.4), classification of 305 official artifacts: healthy 271, degraded 2, low baseline 6, suspect 7, no in-frame baseline 19.
- Seven suspects: Qwen2.5-Coder-3B q2_K/q3_K_S/q3_K_M/q3_K_L, phi3.5:3.8b q2_K, llama3.2:1b q2_K and q3_K_S. Six solve 0/164; llama3.2-1B q3_K_S solves 6 (p.4). 7/305 = 2.3% (Wilson 95% 1.1-4.7%); 3/35 variants = 8.6% (3.0-22.4%).
- Table IV (p.6), 15-task scores (own imatrix as WikiText, code): Qwen q2_K 15, 15 (bartowski 15, AWQ 14, best cal. 113/164); q3_K_S 2, 4 (bartowski 4, best 30); q3_K_M 9, 8 (bartowski 10, AWQ 15, best 125); q3_K_L 7, 8 (bartowski 9, best 86); phi3.5 q2_K plain 0 (4 at current mix), own 9, 8, bartowski 7, best 37. llama3.2-1B: unsloth imatrix files score 1 and 4 of 15, not rebuilt, unattributed.
- Tensor identity (p.5): Qwen tags match rebuild in all 434 tensors; phi3.5 in all 197 once the 32 `attn_qkv` tensors are set to Q2_K; Qwen-1.5B in all 338 (p.6).
- deepseek-coder-1.3B (p.4): all 12 tags including fp16 score 1-6 of 15; fp16 solves 16/164 vs 65.2% on HumanEval reported by its authors; 59% of outputs do not parse; missing pre-tokenizer type (6-8% of prompt tokens differ). 26 of 305 tags lack a pre-tokenizer type. Left unattributed.
- Template failure (p.7): two TheBloke deepseek-coder-6.7B files (Q3_K_M, Q4_K_M) score 5 and 6 of 15 with fallback ChatML; with the instruction template 13 and 15, and 16 -> 98 and 18 -> 101 of 164.
- RQ3 (p.7): truncation >= 0.2 flags 3 of 7 suspects and 10 of 298 others; repetition >= 0.2 flags 3 suspects and 4 others; either >= 0.3 catches 4 suspects and 6 others. Misses Qwen q3_K_M, q3_K_L and llama3.2-1B q3_K_S (fluent, structurally plausible output with no function body; Table V p.6).
- RQ4 (pp.7-8): 66 audited unflagged tags solve 8-41 of 49 audit tasks, none non-functional; stratified 95% upper bound of 22 non-functional among 223 tags (9.9%). Table VIII (p.8): suspects stay at 0 under context 4k/8k, cap 2k, temperature 0.2 with seeds 1-3. Stage-one flags 39 of 305 after a scoring correction (50 before).

## Compute cost

- Screen: 12-105 s of generation per artifact on one consumer GPU, median 30 s, excluding download (p.8).
- Rebuild, quantization, imatrix and perplexity on CPU (Table II); no timings reported for calibration or quantization.

## Hidden assumptions and implementation details

- "Uncalibrated" is inferred from the absence of `quantize.imatrix` keys in GGUF metadata, then confirmed by tensor equality with the author's plain rebuild (p.3).
- Tensor comparison must be order-independent; the originally planned file-order hash reported every plain rebuild as distinct (p.4).
- Rebuilds use a newer llama.cpp than the registry probably did (p.9), yet tensors match exactly.
- The rescue clause of the attribution rule was added after the first rebuild results; the perplexity threshold range was chosen after seeing the builds (pp.3, 7, 9).
- The 15-task suite is easy by construction and was selected on the Qwen2.5-Coder family, where four of seven failures occur (p.8).
- Qwen's "Instruct-AWQ" GGUF files store a separate output head (435 vs 434 tensors), so they differ from the rebuild in more than calibration (p.5).
- llama.cpp refuses to quantize its very lowest-bit types without an imatrix but exempts Q2_K and the Q3_K mixes by design (`tensor_requires_imatrix`, ref [61], p.6).
- HumanEval/15 scoring fault: parallel scoring timed out; fixed by serial re-evaluation (p.3).
- Tied embeddings ruled out as cause: 1.5B ties embeddings like 3B and works; phi3.5 does not tie and fails (p.5).
- Acknowledgment (p.9): AI assistance (Claude) was used to draft text, write scripts and run experiments.

## Buried findings

No appendices. Easy-to-miss items in the main text: the Q3_K-worse-than-Q2_K anomaly after calibration; the 0.5B fallback to 4-bit types; one phi3.5 file reaching users through four storefronts (byte-identical to two HF uploads, tensor-identical to a third, p.7); code calibration beating WikiText by 6-13 tasks with equal perplexity.

## Contradictions with other work stated by the paper

- **Self-correction:** v1 [9] chose referees by distributor (bartowski imatrix files) and called the tags defective conversions; v3 says they are exact uncalibrated quantizations (pp.1, 7).
- **SynConfRoute [21]** measured 0% for Qwen2.5-Coder-3B q2_K via Ollama and attributed it to the precision level, recommending Q4_K_M for models >= 3B; this paper's calibrated Q2_K builds solve about two thirds of HumanEval+ (p.8), though which file SynConfRoute used is unconfirmed.
- **Singh et al. [22]** left open whether unusable q2_K registry builds were mis-quantized or the models incompressible; this paper answers "neither, uncalibrated" for the rebuilt ones (p.2).
- deepseek-coder-1.3B fp16 at 16/164 vs the authors' reported 65.2% HumanEval under their own prompt (p.4).
- Perplexity is not a functional verdict: calibrated Q3_K_M has about 6x fp16 perplexity yet solves 76/164 (p.7).

## Limitations and open questions

- Python code generation only; one registry; one pinned runtime (p.8-9).
- Rescue evidence from two models, mostly Qwen2.5-Coder-3B; llama3.2-1B pair unattributed (gated checkpoint, calibrated third-party builds also fail).
- No mechanism for why 3B collapses while 1.5B survives, nor for the Q3_K residual gap.
- Calibration text effect is not isolated from the weighted scale-search switch.
- No calibration-size or sequence-length ablation; a single setting (100 x 512 tokens).
- Count of seven is a lower bound; full runs find eight more files solving at most 16/164 among non-suspects (seven deepseek-coder-1.3B, plus gemma3-270M q8_0) (p.4).
- Perplexity pre-check false-positive rate unknown.

## Extraction caveats

- Fig. 2 (p.5), the 305-cell heat map of 15-task scores, is extracted as an unaligned stream of numbers; individual cell values cannot be assigned to (variant, level) pairs from the text. Only the caption and the statements in the running text are used here.
- Fig. 3 (p.6) bar labels are extracted as a number sequence; values per level are consistent with the text and Table IV, but the mapping of 13 and 25 for Qwen Q3_K_S to WikiText vs code is inferred from ordering, and the text only gives the range 13-30.
- Tables I, IV, VI, VII, VIII were extracted one cell per line but are unambiguous.
