# Four Over Six · Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling

[arXiv:2512.02010v5](https://arxiv.org/html/2512.02010v5) · Table 6 in HTML and PDF p. 9, Blackwell implementation discussion

**Reported evidence.** For Llama-3.1-8B RTN plus adaptive 4/6, the [PDF row](https://arxiv.org/pdf/2512.02010v5#page=9) prints 80.9, 80.2, 52.6 and 78.0. Their equal-weight mean is 72.925, while the table prints 72.2. Plain RTN prints 72.0 and recomputes to 71.975. On Llama-3.2-1B the printed average falls from 52.3 to 51.9. The paper discusses Blackwell PTX support separately from downstream accuracy.

**Additional check.** For Llama-3.2-1B RTN the printed inputs (58.6, 57.3, 34.3, 60.0) average 52.55 versus the reported 52.3. Qwen3-8B RTN (85.5, 78.6, 54.1, 73.2) averages 72.85 versus 72.3. For each row, ordinary rounding of four one-decimal scores and a one-decimal mean allows at most a 0.10-point discrepancy. Unequal aggregation weights could change these comparisons.

**Control to run.** Check raw task scores and aggregation weights before comparing RTN plus 4/6 against AWQ. Include scale-selection overhead in any kernel test.

**Scope remaining.** Averaging rule, raw task counts, independent scores and end-to-end latency.
