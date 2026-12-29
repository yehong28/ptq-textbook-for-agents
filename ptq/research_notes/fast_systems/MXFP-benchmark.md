# MXFP benchmark · Benchmarking Post-Training Quantization of Large Language Models under Microscaling Floating Point Formats

[arXiv:2601.09555v1](https://arxiv.org/html/2601.09555v1) · Tables 9–10 discussion on W4A16 and W4A8KV8, limitations

**Reported evidence.** For openPangu-Embedded-7B-V1.1 in MXFP, SpinQuant accuracy recovery is 95.10% at W4A16, 94.46% at W4A8 and 94.33% after adding KV8. FlatQuant moves from 96.87% to 97.12% to 97.42%. These are ratios to full precision, distinct from raw accuracy. The authors limit scope to 7B/8B models and exclude NVFP formats.

**Control to run.** Freeze the four-bit weights, then toggle activation and cache quantization independently. Report paired task deltas alongside each baseline.

**Scope remaining.** Exact accelerator, native format execution, sampling uncertainty and larger models.
