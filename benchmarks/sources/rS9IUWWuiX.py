# Block-GTQ: RoPE-Block Rate Allocation for KV-Cache Quantization
table(6, "Table 1", [dict(method="Uniform TQ-MSE"), dict(method="Block-GTQ"),
    dict(method="Block-GTQ", metric="relative MAE reduction", unit="%", direction="higher"),
    dict(method="Block-GTQ", metric="layers won", direction="higher")
], [
    (dict(model="Qwen2.5-3B"), "6.43 3.23 49.9 36/36"),
    (dict(model="Qwen2.5-14B"), "4.14 2.61 37.1 48/48"),
    (dict(model="Qwen3-8B"), "5.81 2.96 49.0 36/36"),
    (dict(model="Qwen3-30B-A3B"), "6.76 3.00 55.6 48/48"),
    (dict(model="Llama-3.1-8B"), "3.80 2.55 32.7 32/32"),
    (dict(model="DS-R1-Llama-8B"), "3.44 2.33 32.2 32/32"),
    (dict(model="DS-R1-Qwen-7B"), "11.44 2.40 79.1 28/28"),
    (dict(model="Mistral-Nemo-12B"), "3.46 2.28 34.2 40/40"),
    (dict(model="GLM-4-9B"), "7.30 4.51 38.2 40/40"),
    (dict(model="DS-V2-Lite"), "6.01 3.87 35.5 27/27"),
], benchmark="RoPE-logit fidelity", protocol="K only, 3 logical bits", metric="layer-averaged MAE", direction="lower")
niah = dict(benchmark="NIAH", metric="six-task mean", direction="higher", unit="%", model="Llama-3.1-8B-Instruct")
rates = [dict(kv_bits=x) for x in ["K2V2","K3V3"]]
table(7, "Table 2a", rates, [
    (dict(calibration="WikiText-2, 64 tokens"), "95.68 98.46"),
    (dict(calibration="WikiText-2, 128 tokens"), "94.28 98.63"),
    (dict(calibration="WikiText-2, 256 tokens"), "94.08 97.33"),
    (dict(calibration="WikiText-2, 512 tokens"), "95.79 98.01"),
    (dict(calibration="WikiText-2, 1024 tokens"), "93.27 98.29"),
    (dict(calibration="WikiText-2, 2048 tokens"), "97.36 98.40"),
], method="Block-GTQ", **niah)
table(7, "Table 2b", rates, [
    (dict(calibration="WikiText-2, 2048 tokens"), "97.36 98.40"),
    (dict(calibration="PG19, 2048 tokens"), "97.08 98.12"),
    (dict(calibration="C4, 2048 tokens"), "94.58 98.23"),
    (dict(calibration="code, 2048 tokens"), "93.66 98.06"),
], method="Block-GTQ", **niah)

aime = [dict(model=m, benchmark="AIME " + year) for m in ("DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-7B") for year in ("2024","2025")]
reasoning = dict(metric="avg@8", unit="%", direction="higher", kv_bits="K3V2")
table(7, "Table 2c", aime, [
    (dict(calibration="WikiText-2, 2048 tokens"), "27.50 25.42 49.58 38.75"),
    (dict(calibration="MATH, 2048 tokens"), "27.50 25.83 51.67 37.50"),
], method="Block-GTQ", protocol="Stress", **reasoning)
table(7, "Table 3", [dict(kv_bits="K2V2")], [
    (dict(protocol="Mean Q/K energy"), "97.36"),
    (dict(protocol="Direct RoPE logit"), "97.22"),
    (dict(protocol="Paired norm product"), "89.84"),
    (dict(protocol="Weight only"), "85.10"),
    (dict(protocol="Maximum"), "96.77"),
    (dict(protocol="Key only"), "95.29"),
    (dict(protocol="Geometric mean"), "95.12"),
    (dict(protocol="Query only"), "94.05"),
], method="Block-GTQ", **niah)

cols = [dict(method="fp16", kv_bits="16"), dict(method="TQ-MSE"), dict(method="Block-GTQ")]
table(8, "Table 4a", cols, [
    (dict(model="Llama-3.1-8B-Instruct", protocol="K3V3 panel, 4K–128K, 11 depths, three trials per cell"), "99.55 97.73 98.40"),
    (dict(model="Llama-3.1-8B-Instruct", protocol="K2V2 panel, 4K–128K, 11 depths, three trials per cell"), "99.55 70.62 97.36"),
    (dict(model="Qwen2.5-7B-Instruct", protocol="K3V3 panel, 4K–128K, 11 depths, three trials per cell"), "72.22 0.00 72.25"),
    (dict(model="Qwen2.5-7B-Instruct", protocol="K2V2 panel, 4K–128K, 11 depths, three trials per cell"), "72.22 0.00 61.70"),
], **niah)
table(8, "Table 4b", cols, [
    (dict(model="Llama-3.1-8B-Instruct", protocol="K3V3 panel"), "49.73 47.37 48.56"),
    (dict(model="Llama-3.1-8B-Instruct", protocol="K2V2 panel"), "49.73 33.67 44.89"),
    (dict(model="Llama-3.1-70B-Instruct", protocol="K3V3 panel"), "52.66 51.77 52.39"),
    (dict(model="Llama-3.1-70B-Instruct", protocol="K2V2 panel"), "52.66 47.20 50.14"),
], benchmark="LongBench-EN", metric="16-task mean", direction="higher")
table(8, "Table 5", aime, [
    (dict(method="fp16", protocol="Stress", kv_bits="16"), "43.33 28.75 54.17 37.92"),
    (dict(method="Uniform TQ-MSE", protocol="Stress"), "26.25 20.00 0.00 0.00"),
    (dict(method="Block-GTQ", protocol="Stress"), "27.50 25.42 49.58 38.75"),
    (dict(method="fp16", protocol="Protected", kv_bits="16"), "43.33 28.75 54.17 37.92"),
    (dict(method="Uniform TQ-MSE", protocol="Protected"), "37.92 26.67 7.50 8.75"),
    (dict(method="Block-GTQ", protocol="Protected"), "43.75 30.00 54.17 37.50"),
], **reasoning)
coverage("Main Tables 1–4 and controlled comparisons in Table 5. Calibration deltas, cross-family AIME rows, figures and appendix excluded.")
