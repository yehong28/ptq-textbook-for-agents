# ROSAQ · v2

[arXiv:2506.13472 v2](https://arxiv.org/pdf/2506.13472v2#page=4) · §§3.2–4.1, Table 1

**Mechanism.** PCA ranks projected channels by activation eigenvalue. Keep the salient group in FP16 and quantize the rest in groups of 128. The mixed storage budget therefore matters.

**Reported result.** LLaMA3-8B, nominal INT4 G128. ROSAQ gives WikiText-2 perplexity 6.50 versus AWQ 6.53 and zero-shot MMLU 60.97 versus 60.48. The GPTQ perplexity of 6.50 is borrowed from another paper.

**Test to run.** Allocate the same number of FP16 channels to a random basis and include projection and index bytes. A tie would undermine the PCA explanation.

**Unchecked.** Actual packed cost, sensitivity to calibration draw and reproduced evaluation.
