# Not All Reconstruction Errors Matter: Score-Guided Block-wise Reconstruction for Low-Bit LLM Quantization
four = [
    dict(benchmark="WikiText2", metric="perplexity", direction="lower", unit=None),
    dict(benchmark="CSR6", metric="mean accuracy", shots="0"),
    dict(benchmark="MMLU", metric="accuracy", shots="5"),
    dict(benchmark="IFEval", metric="prompt-level strict accuracy"),
]
six = four + [dict(benchmark=b, metric="score") for b in ("GSM8K", "MATH500")]
settings = dict(calibration="Alpaca + C4", unit="%", direction="higher")
fp = dict(method="Full precision", weight_bits=None, group_size=None, calibration=None)

table(6, "Table 1", four, [
    (dict(fp, model="Qwen3-4B-Instruct"), "9.40 73.0 72.6 82.6"),
    (dict(fp, model="Llama-3.1-8B-Instruct"), "6.75 75.9 68.2 73.8"),
    (dict(fp, model="Qwen3-8B"), "9.00 74.2 74.8 81.0"),
    (dict(fp, model="Qwen2.5-14B-Instruct"), "5.25 78.9 79.9 78.2"),
    (dict(model="Qwen3-4B-Instruct", method="Block-AP"), "40.82 57.4 48.9 40.3"),
    (dict(model="Qwen3-4B-Instruct", method="Block-AP + SABRE"), "29.30 59.6 50.9 43.3"),
    (dict(model="Llama-3.1-8B-Instruct", method="Block-AP"), "352.87 48.3 24.7 10.2"),
    (dict(model="Llama-3.1-8B-Instruct", method="Block-AP + SABRE"), "22.36 61.3 42.5 26.1"),
    (dict(model="Qwen3-4B-Instruct", method="FlexRound"), "29.58 62.9 55.1 52.7"),
    (dict(model="Qwen3-4B-Instruct", method="FlexRound + SABRE"), "24.71 63.3 56.5 54.9"),
    (dict(model="Llama-3.1-8B-Instruct", method="FlexRound"), "1832.63 50.6 48.8 11.3"),
    (dict(model="Llama-3.1-8B-Instruct", method="FlexRound + SABRE"), "472.92 51.3 49.0 46.8"),
    (dict(model="Qwen3-8B", method="Block-AP"), "4.5×10^6 51.4 46.0 21.1"),
    (dict(model="Qwen3-8B", method="Block-AP + SABRE"), "26.05 64.1 50.3 28.5"),
    (dict(model="Qwen3-8B", method="FlexRound"), "90.22 65.4 55.2 44.4"),
    (dict(model="Qwen3-8B", method="FlexRound + SABRE"), "23.44 65.8 56.6 45.5"),
    (dict(model="Qwen2.5-14B-Instruct", method="Block-AP"), "4.5×10^6 63.5 24.3 11.5"),
    (dict(model="Qwen2.5-14B-Instruct", method="Block-AP + SABRE"), "13.07 69.5 57.3 47.7"),
    (dict(model="Qwen2.5-14B-Instruct", method="FlexRound"), "2.1×10^7 53.4 26.9 11.6"),
    (dict(model="Qwen2.5-14B-Instruct", method="FlexRound + SABRE"), "12.43 68.6 57.8 41.0"),
], weight_bits="2", group_size="128", **settings)

channels = [dict(c, protocol="W3 per-channel panel") for c in six]
groups = [dict(c, protocol="W3g128 panel", group_size="128") for c in six]
table(6, "Table 2", channels + groups, [
    (dict(fp, model="Qwen3-4B-Instruct", weight_bits="16", format="FP16"), "9.40 73.0 72.6 82.6 92.5 73.8 9.40 73.0 72.6 82.6 92.5 73.8"),
    (dict(fp, model="Qwen3-8B", weight_bits="16", format="FP16"), "9.00 74.2 74.8 81.0 88.3 75.8 9.00 74.2 74.8 81.0 88.3 75.8"),
    (dict(model="Qwen3-4B-Instruct", method="Block-AP"), "15.61 68.7 65.2 65.8 77.3 48.2 13.32 69.6 66.3 70.1 79.6 60.2"),
    (dict(model="Qwen3-4B-Instruct", method="Block-AP + SABRE"), "14.96 69.1 66.2 69.3 78.8 50.4 12.43 70.0 66.7 73.9 82.2 61.0"),
    (dict(model="Qwen3-4B-Instruct", method="OmniQuant"), "18.77 65.4 58.4 62.8 58.4 36.8 13.22 66.7 64.3 72.5 77.9 59.8"),
    (dict(model="Qwen3-4B-Instruct", method="OmniQuant + SABRE"), "14.12 67.9 61.8 63.4 62.8 39.2 11.48 68.2 65.3 72.8 80.4 60.0"),
    (dict(model="Qwen3-4B-Instruct", method="FlexRound"), "13.78 70.5 68.0 74.1 83.3 66.8 11.52 70.6 68.8 75.2 87.0 68.6"),
    (dict(model="Qwen3-4B-Instruct", method="FlexRound + SABRE"), "13.15 69.8 68.3 74.5 83.9 67.4 11.07 71.1 69.3 76.7 87.0 69.4"),
    (dict(model="Qwen3-8B", method="Block-AP"), "12.98 72.5 69.0 67.7 75.1 53.8 11.24 72.9 70.0 73.6 79.0 62.0"),
    (dict(model="Qwen3-8B", method="Block-AP + SABRE"), "12.43 73.2 69.7 68.2 74.7 56.6 11.11 72.6 70.6 75.8 77.5 61.2"),
    (dict(model="Qwen3-8B", method="OmniQuant"), "15.23 67.4 64.3 60.4 42.8 38.0 11.83 71.2 69.2 68.9 75.7 56.8"),
    (dict(model="Qwen3-8B", method="OmniQuant + SABRE"), "11.69 69.0 64.8 67.7 58.0 42.2 10.49 71.8 68.8 74.7 80.4 58.4"),
    (dict(model="Qwen3-8B", method="FlexRound"), "11.96 73.8 71.5 72.5 81.2 62.4 10.63 73.8 71.5 77.3 81.3 67.0"),
    (dict(model="Qwen3-8B", method="FlexRound + SABRE"), "11.76 73.9 71.2 76.5 81.7 63.8 10.24 73.6 72.2 78.6 84.8 68.2"),
], weight_bits="3", **settings)

table(8, "Table 3", [dict(c, weight_bits=b) for b in ("3", "2") for c in four], [
    (dict(method="MSE (Block-AP)"), "13.32 69.6 66.3 70.1 40.82 57.4 48.9 40.3"),
    (dict(method="SABRE (full)"), "12.43 70.0 66.7 73.9 29.30 59.6 50.9 43.3"),
    (dict(method="Direction term only (normalized, no MSE)"), "17.48 63.5 58.2 56.0 6.4×10^5 40.5 24.2 11.3"),
    (dict(method="Unnormalized, original strength"), "12.70 69.6 66.3 71.5 52.31 58.1 50.2 43.1"),
    (dict(method="Block-wise scaling only"), "15.02 66.2 61.5 64.3 44.10 54.9 28.2 22.6"),
    (dict(method="Token-shared normalized Fisher"), "12.87 69.8 66.3 69.7 49.27 59.6 48.9 39.9"),
    (dict(method="Shared mean score vector"), "13.35 69.4 66.0 72.1 52.97 58.0 50.3 43.1"),
    (dict(method="Token-shuffled score vectors"), "13.24 69.1 66.2 70.1 45.96 58.8 49.2 38.6"),
    (dict(method="Coordinate-diagonal approximation"), "13.03 69.1 66.1 68.9 40.74 58.1 48.3 42.3"),
], model="Qwen3-4B-Instruct", protocol="Block-AP, λ=1000, ρ=0.94", group_size="128", **settings)
coverage("Main Tables 1–3. Scientific notation uses ^ for detached exponents. Table 2 preserves the full-precision reference under each granularity. Figures, inline experiments and appendix excluded.")
