# GAP: Generation-Aligned Paired Fidelity Evaluation for GGUF-Quantized VLMs
common = dict(method="GAP", benchmark="MMMU-Pro, MATH-Vision, MMStar, OCRBench, OCRBench v2, BLINK", split="Main set")
table(8, "Table 1", [
    dict(metric="candidate pairs"),
    dict(metric="median paired-to-unpaired SNR ratio"),
    dict(metric="median paired N80 with 95% interval"),
    dict(metric="median independent N80 with 95% interval"),
], [
    (dict(protocol="Non-thinking, close"), ["81", "2.01", "10949 [5155, 13117]", "censored [censored, censored]"]),
    (dict(protocol="Non-thinking, non-close"), ["554", "1.41", "149 [120, 162]", "318 [273, 352]"]),
    (dict(protocol="Thinking, close"), ["129", "3.68", "353 [301, 451]", "5471 [4869, 6175]"]),
    (dict(protocol="Thinking, non-close"), ["617", "2.02", "7 [6, 7]", "18 [16, 19]"]),
], model="Pooled model–mode pairs in §4", notes="Equal-weight lower medians with nominal 95% intervals from 5,000 bootstrap resamples.", **common)

table(9, "Table 2", [
    dict(metric="median absolute SNR (non-thinking)"),
    dict(metric="median absolute SNR (thinking)"),
    dict(metric="median within-pair thinking/non-thinking ratio"),
], [
    (dict(protocol="All lengths, unmatched"), "0.216 1.084 3.769"),
    (dict(protocol="129–1024, unmatched"), "0.784 1.370 1.360"),
    (dict(protocol="129–256, matched"), "0.793 1.006 1.251"),
    (dict(protocol="257–512, matched"), "0.907 1.436 1.279"),
    (dict(protocol="513–1024, matched"), "0.969 1.676 1.291"),
], model="Six dual-mode models pooled", notes="544 shared candidate pairs. Full natural completions scored up to 1,024 tokens non-thinking and 2,048 thinking.", **common)
coverage("Main Tables 1–2. Measurements concern the power of paired quantization comparisons pooled across models. Individual model quality, plot readings and appendix tables excluded.")
