# AAAC · v2

[arXiv:2605.08692 v2](https://arxiv.org/pdf/2605.08692v2#page=5) · §3.2 and Tables 2–3

**Mechanism.** Fit two activation-weighted scalar codebooks per layer. Each group of S weights selects one. When selection and scale groups coincide the authors reuse the scale sign bit, assuming a compatible positive-scale format.

**Reported result.** Llama-3.1-8B W4A16 G128 WikiText-2. AWQ gives 6.65. AAAC gives 6.68 at S=128 and 6.56 at S=16. The finer choice adds 1/16 bit per weight in selection metadata.

**Test to run.** Budget selector and dictionary bytes before comparing the finer option to AWQ. Test a single learned table to isolate the benefit of switching.

**Unchecked.** Packed-format compatibility, timing and independent execution.
