# ARB-LLM · v3

[arXiv:2410.03129 v3](https://arxiv.org/pdf/2410.03129v3#page=9) · §3 overview, Fig. 4, Table 4a–b

**Mechanism.** Alternating refinement adjusts binarization parameters. The RC variant adjusts row and column scales. Combining column and group bitmaps is an additional intervention.

**Reported result.** LLaMA-7B WikiText-2 perplexity with the bitmap method is 22.67 for ARB, 21.81 with the calibration update and 14.03 with RC. Removing the bitmap method from the calibration variant gives 26.29.

**Test to run.** Cross scale updates with bitmap choice at fixed total bytes. The RC advantage may depend on the bitmap.

**Unchecked.** Full mask cost, variance and independent execution.
