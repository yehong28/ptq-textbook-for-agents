# Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness

[arXiv:2609.30820v1](https://arxiv.org/pdf/2609.30820v1#page=8) · Table 2 and accompanying text, p. 8, additional bit widths and §6.2, p. 9

**Later recurrent states matter even after matching the number of activation rows.**

Huginn 3.5B on full GSM8K at simulated G128 INT4 gives 26.9% for one-step GPTQ, 27.9% for nearest rounding and 35.0% for 32-step calibration. The reported 102% recovery follows from (462 − 368)/(460 − 368) on 1,319 items. At grouped INT3 the reported equal-row variant gives 17.44% versus 5.84% one-step and 20.70% full trajectory.

**Limit.** The equal-row comparison cited here is INT3. With identical INT4 weights, Marlin reaches 34.0% versus simulated 35.0%. The reported 1.21× is a seven-token forward pass on an A100 at batch one.

**Comparison to run.** Hold total activation rows and prompt IDs fixed. Compare repeated step zero, uniform steps and late-only states. Repeat with an actual packed kernel and isolate the loop-entry adapter from the shared core.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
