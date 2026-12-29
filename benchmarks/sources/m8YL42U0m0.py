# Two-pass Trajectory Calibration for Compensation-based Post-training Quantization
models = [dict(model=m) for m in ("Llama-2-7B", "Llama-2-13B", "Llama-2-70B", "Llama-3-8B", "Mistral-7B", "Sheared-2.7B")]
fp = dict(method="FP16", weight_bits="16", format="FP16", calibration=None)
settings = dict(calibration="C4", notes="Per-channel, mean of three calibration seeds.")
ppl = dict(benchmark="WikiText-2", metric="perplexity", direction="lower")
table(6, "Table 1", models, [
    (dict(fp, protocol="4-bit panel"), "5.472 4.884 3.321 6.136 5.252 6.906"),
    (dict(method="QEP + RtN uniform", weight_bits="4"), "6.012 5.166 3.624 7.967 5.868 7.411"),
    (dict(method="QEP + RtN codebook", weight_bits="4"), "5.752 5.134 3.505 6.906 5.520 7.203"),
    (dict(method="QEP + GPTQ uniform", weight_bits="4"), "5.964 5.114 3.569 10.17 5.537 7.289"),
    (dict(method="QEP + GPTQ codebook", weight_bits="4"), "5.717 5.110 3.497 6.791 5.491 7.155"),
    (dict(method="QEP + GPTQ codebook + 2PTC", weight_bits="4"), "5.689 5.084 3.487 6.754 5.485 7.141"),
    (dict(method="QEP + QuIP uniform", weight_bits="4"), "5.719 5.071 3.529 6.834 5.444 7.153"),
    (dict(method="QEP + QuIP codebook", weight_bits="4"), "5.634 5.004 3.426 6.535 5.368 7.064"),
    (dict(method="QEP + QuIP codebook + 2PTC", weight_bits="4"), "5.625 5.005 3.425 6.530 5.371 7.068"),
    (dict(fp, protocol="3-bit panel"), "5.472 4.884 3.321 6.136 5.252 6.906"),
    (dict(method="QEP + RtN uniform", weight_bits="3"), "17.31 7.521 5.645 86.73 10.02 12.35"),
    (dict(method="QEP + RtN codebook", weight_bits="3"), "6.241 5.587 3.845 8.626 6.069 7.817"),
    (dict(method="QEP + GPTQ uniform", weight_bits="3"), "8.236 6.259 4.732 38.39 7.351 9.234"),
    (dict(method="QEP + GPTQ codebook", weight_bits="3"), "6.202 5.509 3.838 8.310 6.001 7.704"),
    (dict(method="QEP + GPTQ codebook + 2PTC", weight_bits="3"), "6.178 5.455 3.821 8.161 5.968 7.676"),
    (dict(method="QEP + QuIP uniform", weight_bits="3"), "6.933 5.940 4.446 9.973 6.428 8.362"),
    (dict(method="QEP + QuIP codebook", weight_bits="3"), "6.061 5.308 3.713 7.518 5.713 7.521"),
    (dict(method="QEP + QuIP codebook + 2PTC", weight_bits="3"), "6.041 5.299 3.706 7.509 5.702 7.507"),
    (dict(fp, protocol="2-bit panel"), "5.472 4.884 3.321 6.136 5.252 6.906"),
    (dict(method="QEP + RtN uniform", weight_bits="2"), ["1.2×10^5", "84 299", "25 999", "7.2×10^5", "53 808", "1.2×10^5"]),
    (dict(method="QEP + RtN codebook", weight_bits="2"), "18.80 124.8 8.094 438.6 42.70 27.43"),
    (dict(method="QEP + GPTQ uniform", weight_bits="2"), ["5 732", "2 375", "70.09", "2.8×10^5", "1 622", "1 389"]),
    (dict(method="QEP + GPTQ codebook", weight_bits="2"), "11.95 13.09 6.131 41.18 15.83 16.58"),
    (dict(method="QEP + GPTQ codebook + 2PTC", weight_bits="2"), "10.55 8.754 5.807 34.93 13.54 14.29"),
    (dict(method="QEP + QuIP uniform", weight_bits="2"), ["723.8", "94.90", "16.50", "3 262", "61.68", "93.92"]),
    (dict(method="QEP + QuIP codebook", weight_bits="2"), "10.08 7.942 5.381 17.40 9.366 12.37"),
    (dict(method="QEP + QuIP codebook + 2PTC", weight_bits="2"), "9.534 7.561 5.192 15.91 8.729 11.73"),
], **ppl, **settings)

table(8, "Table 2", models, [
    (fp, "77.4 79.3 81.7 79.6 80.3 72.8"),
    (dict(method="QEP + GPTQ uniform"), "43.7 42.5 49.1 42.2 43.5 44.4"),
    (dict(method="QEP + GPTQ codebook"), "64.6 59.1 76.7 63.4 63.8 58.1"),
    (dict(method="QEP + GPTQ codebook + 2PTC"), "66.0 68.5 77.4 63.5 66.1 60.0"),
    (dict(method="QEP + QuIP uniform"), "45.9 48.8 58.0 43.2 47.9 46.0"),
    (dict(method="QEP + QuIP codebook"), "67.9 71.9 78.7 65.1 70.5 62.3"),
    (dict(method="QEP + QuIP codebook + 2PTC"), "68.4 72.5 79.1 62.3 71.2 63.2"),
], weight_bits="2", benchmark="ARC-Easy, PIQA, StoryCloze", metric="average accuracy", shots="0", unit="%", direction="higher", **settings)

pooled = dict(model="Six-model mean (Table 1 suite)")
table(8, "Table 3", [dict(protocol="Fit on " + t) for t in ("W", "W∗", "W+")] + [
    dict(metric="relative perplexity change W∗ to W+", unit="%")
], [
    (dict(method="QEP + GPTQ", weight_bits="4"), "5.630 5.627 5.607 −0.36"),
    (dict(method="QEP + GPTQ", weight_bits="3"), "6.264 6.261 6.210 −0.81"),
    (dict(method="QEP + GPTQ", weight_bits="2"), "21.646 17.462 14.645 −16.14"),
    (dict(method="QEP + QuIP", weight_bits="4"), "5.504 5.505 5.504 −0.02"),
    (dict(method="QEP + QuIP", weight_bits="3"), "5.971 5.972 5.961 −0.19"),
    (dict(method="QEP + QuIP", weight_bits="2"), "10.229 10.423 9.775 −6.22"),
], **ppl, **settings, **pooled)

table(8, "Table 4", [
    dict(metric="wins", unit=None, direction="higher"),
    dict(metric="mean relative perplexity change with bootstrap 95% CI"),
    dict(metric="median relative perplexity change"), dict(metric="minimum relative change"),
    dict(metric="maximum relative change"), dict(metric="one-sided Wilcoxon p", unit=None, direction=None)
], [
    (dict(method="QEP + GPTQ", weight_bits="4"), ["17/18", "-0.35% [-0.44, -0.26]", "-0.41", "-0.59", "+0.05", "< 10^−4"]),
    (dict(method="QEP + GPTQ", weight_bits="3"), ["18/18", "-0.75% [-1.18, -0.44]", "-0.46", "-3.74", "-0.11", "< 10^−4"]),
    (dict(method="QEP + GPTQ", weight_bits="2"), ["18/18", "-15.47% [-19.83, -11.70]", "-13.11", "-37.91", "-5.21", "< 10^−4"]),
    (dict(method="QEP + QuIP", weight_bits="4"), ["10/18", "-0.02% [-0.08, +0.03]", "-0.02", "-0.23", "+0.21", "0.261"]),
    (dict(method="QEP + QuIP", weight_bits="3"), ["14/18", "-0.20% [-0.30, -0.09]", "-0.20", "-0.73", "+0.21", "0.001"]),
    (dict(method="QEP + QuIP", weight_bits="2"), ["18/18", "-5.71% [-6.65, -4.87]", "-5.25", "-10.92", "-2.76", "< 10^−4"]),
], unit="%", benchmark="WikiText-2", direction="lower", model="Six models × three seeds", protocol="Per-channel codebook to 2PTC, paired calibration")
coverage("Main Tables 1–4. Table 1 retains grouping spaces and uses ^ for exponents. Table 4 includes paired statistics. Figures and appendix results excluded.")
