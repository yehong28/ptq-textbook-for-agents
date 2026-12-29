# Evaluation: paper summaries

## 1. Evaluating Quantized Large Language Models

Source note: `ptq/papers/EvaluatingQuantizedLLMs.md` (Li et al., ICML 2024, arXiv:2402.18158v2).

**Idea.** This is an evaluation paper, not a method paper. It applies round-to-nearest PTQ separately to three tensor types: weights, activations and the KV cache. It does this across 11 model families from 125M to 180B parameters and measures five task types: basic NLP, emergent abilities, trustworthiness, dialogue and long context. It then checks whether AWQ and SmoothQuant recover the loss, and recommends for each task the lowest bit-width whose loss stays under 2%. Its stated advance over earlier evaluations is covering the KV cache and a wider set of abilities (pp.1-2).

**Concrete result.** Table 5 (p.6), LAMBADA accuracy on LLaMA2. At W3, RTN takes the 7B model from 73.32 to 66.41 and AWQ recovers it to 69.63; the 70B model goes from 78.96 to 76.46 with RTN and 78.73 with AWQ. At W2 the 7B model scores 0.00 under either method, and at W4A4 SmoothQuant only lifts 7B from 4.31 to 25.56. So 3 bits is a loss that shrinks with model size, while 2 bits and W4A4 are collapse. More broadly, W4, KV4 and W4A8 stay mostly within 2% on basic NLP tasks (p.4), but dialogue, long context and small-model emergent abilities need more bits (Table 1, p.2).

**My take (my own view, not the paper's).** The value is the breadth, especially the KV-cache axis and the evidence that "4 bits is safe" depends on the task. Nearly every number is RTN, so its W3 and W2 conclusions describe RTN, not reconstruction-based methods such as GPTQ, which are absent. The AWQ and SmoothQuant calibration settings are never disclosed, so those columns are hard to compare with other papers. One cell needs caution: LLaMA2-70B at W2 scores 16.96 with RTN and 0.00 with AWQ, without comment. I would use this paper to decide which tasks to test, not to rank methods.

**Coverage gap.** The note read figures only as extracted text, so most curve values are unavailable. Nothing above depends on them.

## 2. Broken on Arrival: Non-Functional Quantized LLM Artifacts in Public Model Registries and How to Catch Them

Source note: `ptq/papers/BrokenOnArrival.md` (Patodiya, arXiv:2609.05881v3, 29 Oct 2026; submitted to the IEEE, not stated as accepted).

**Idea.** This is a software-engineering audit, not a quantization method. It asks how many quantized GGUF files in public registries simply do not work, and whether the cause is a corrupted file, the recipe, the model, the chat template or the backend. The author screens 305 official Ollama tags with a 15-task HumanEval+ suite, confirms suspects on all 164 tasks, then rebuilds each suspect from the original checkpoint and compares tensors. Seven tags (2.3%) are non-functional, all at q2_K to q3_K_L in models of at most 4B parameters (p.4). The five that were rebuilt are tensor-for-tensor identical to a plain rebuild, so they are exact uncalibrated quantizations, not corrupted files (p.5).

**Concrete result.** Fig. 3 (p.6), Qwen2.5-Coder-3B on HumanEval+ out of 164: the plain build solves 0 at all four failing levels. Adding an importance matrix, with weights, toolchain and tensor mix held fixed, takes Q2_K to 106 (WikiText calibration) or 113 (code calibration), Q3_K_M to 76 or 89, and Q3_K_L to 80 or 86. Q3_K_S stays at 13-30 and is not rescued. In Table VII (p.7) the library q2_K has perplexity 66,391 against 11.5 for fp16, and the calibrated Q2_K has 14.4.

**My take (my own view, not the paper's).** The lesson is that "2-bit is broken" can really mean a calibration step was skipped. Code calibration also beat WikiText by 6 to 13 tasks with perplexity within 4% (p.6), so perplexity alone misses it. I would cite it with care. It is a single-author preprint whose v3 retracts v1's diagnosis, and the rescue evidence rests mostly on one model. The paper itself says that supplying an imatrix also switches llama.cpp to a weighted scale search, so the calibration text is not isolated (p.6). Calibrated Q2_K beating calibrated Q3_K is left unexplained.

**Coverage gap.** The Fig. 2 heat map did not extract per cell, and which of 13 and 25 belongs to WikiText at Q3_K_S is inferred, so I give only the range.

## 3. A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application and Frontier

Source note: `ptq/papers/QuantizationSurvey.md` (Gao, Zhang, Li et al., arXiv:2612.04985v1, 3 Dec 2026; no venue printed).

**Idea.** The survey argues that the usual labels (PTQ versus QAT, weight-only versus weight-activation, uniform versus non-uniform) each answer a different question and do not make methods comparable (Sec. 2.1, p.5). It describes every method along three perspectives instead: representation (which tensors, transformation, granularity, mapping, bit width), optimization (data, objective scope from single weight up to whole model, variables) and system (how it is deployed and executed). Table 1 (pp.46-48) places roughly 115 methods on these axes. It contributes no new method and no experiments; every number is collected from other papers.

**Concrete result.** Table 3 (p.51), WikiText-2 perplexity for weight-only quantization of Llama-2-7B, with FP16 at 5.47. Around 4 bits the listed methods span 5.54 (GPTAQ) to 5.83 (GPTQ). Around 3 bits the span is 5.72 (EfficientQAT at 3.15 bits) to 8.37 (GPTQ at 3 bits). At 2 bits it runs from 6.66 (QuIP#) to 37.37 (OmniQuant). This supports the survey's reading that methods are close near 4 bits and that the gap widens sharply near 2 bits (pp.49-50).

**My take (my own view, not the paper's).** For an evaluation topic, the useful part is the "evaluation scope" framing and the weak part is the tables. No calibration dataset, sample count or sequence length is given for any row in Tables 3 and 4, so the rows mix different setups. The 2-bit comparison also sets methods that fine-tune beside pure layer-wise PTQ without flagging it. I would treat Table 3 as a pointer to primary sources, not a ranking. The calibration-sensitivity section (Sec. 8.4, pp.63-64) offers citations and a proposed protocol, not evidence. Only WikiText-2 perplexity is tabulated, which the two papers above suggest cannot show whether a model still works.

**Coverage gap.** The note skimmed the references only, and there is no appendix. Tables were linearised one cell per line, so column alignment should be checked against the PDF.
