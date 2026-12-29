# PB-LLM · v2

[arXiv:2310.00034 v2](https://arxiv.org/pdf/2310.00034v2#page=9) · §3, p.5 and Table 3

**Mechanism.** Binarize ordinary weights and protect a salient fraction with higher precision. PB-GPTQ adds error compensation. The retrained alternative is a separate experiment.

**Reported result.** LLaMA-7B WikiText-2 perplexity rises from 6.3089 at 50% salient to 17.1929 at 20% and 85.7838 at 10%. FP gives 5.6770. Changing the fraction changes storage.

**Test to run.** Compare saliency criteria under identical protected fractions and mask costs. If a random mask matches the score, attribution to detection weakens.

**Unchecked.** Exact physical mask layout, training variant and independent runs.
