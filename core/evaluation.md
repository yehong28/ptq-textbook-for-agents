# Evaluation and reliability

On the same n prompts, let L count correct answers lost and G count errors repaired. Accuracy changes by `(G−L)/n`. The correctness flip rate is `(G+L)/n`. Equal accuracy can coexist with many changed decisions.

**First check.** Pair predictions by stable item ID and preserve the raw outputs. Resample independent problems with both models together. Keep variants or repeated generations from one problem in one cluster. Report failures and missing pairs before interpreting a small difference.

**In the code.** Check the first scored target ID. The [IntactKV perplexity path](../implementations/traces/IntactKV.md) omits the prediction immediately following BOS. Compare identical sets of positions before interpreting a change in average loss.

## Evidence

- [Accuracy Is Not All You Need, §2, Flips](https://arxiv.org/abs/2407.09141v1) — Correctness flips count both newly correct and newly wrong answers while excluding changes between two wrong answers.
- [Evaluating Quantized LLMs, §3.2, Fig. 2](https://arxiv.org/abs/2402.18158v2) — The basic-task experiments separately vary weight, activation and cache precision to compare their effects across model sizes.
- [Jin et al., Table 3, p. 7](https://arxiv.org/abs/2402.16775v2) — For GPTQ and SpQR at 3–4 bits, the study correlates each benchmark separately with mean perplexity across three corpora.
- [Multilingual evaluation, §§3.2–3.3, pp. 4–5](https://arxiv.org/abs/2407.03211v2) — Human and model judges rate the same multilingual pairs. Human comparisons shuffle FP16 and quantized outputs.
- [Adding Error Bars to Evals, §4.2, Eq. 7](https://arxiv.org/abs/2411.00640v1) — For n independent paired items, SE = sample standard deviation of the within-item differences divided by √n.
- [Adding Error Bars to Evals, §2.2, Eq. 4](https://arxiv.org/abs/2411.00640v1) — Cluster-adjusted errors include within-cluster cross-products and assume independent clusters.
- [Small-sample coverage study, §3.1, Fig. 2](https://arxiv.org/abs/2503.01747v3) — In the paper’s independent binary-question simulation at N=100, nominal 95% normal intervals covered about 92.5% of the time.

[Implementation](../details/evaluation.md) · [Numerical test](../checks/evaluation.py) · [More papers](../papers/evaluation.md)

Related · [caps, graders and stopping](reasoning.md)
