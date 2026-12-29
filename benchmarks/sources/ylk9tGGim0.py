# CPU-NPU Cooperative LM-head Quantization for Efficient On-Device Language Generation
models = ["Llama3.2-3B-Instruct","Gemma3-4B-it","Qwen3-4B-Instruct-2507"]
avg = "Four-task average"
table(5, "Table 1", [dict(protocol=k,metric=m) for k in ["K=64","K=128"] for m in ["Recall","Mass","Coverage ≥0.8"]], [
    (dict(method="FP16 baseline (full model)", effective_bits="16.00"), "100.00 97.00 97.83 100.00 98.09 99.41"),
    (dict(method="RTN W2 (GS=64)", effective_bits="2.25"), "98.02 92.59 87.78 99.31 95.53 94.34"),
    (dict(method="RTN W2 (PC)", effective_bits="2.00"), "32.41 31.47 20.95 37.32 36.68 24.64"),
    (dict(method="VGMP + FT (PC)", effective_bits="2.14"), "98.35 94.36 92.13 98.87 96.06 95.76"),
], model=models[1], benchmark="WikiText-2",split="test", direction="higher", unit="%", notes="Precision refers to LM-head.")
table(7, "Table 2", [dict(benchmark=x) for x in ["MMLU-Pro","AIME 1983–2024","IFEval strict prompt level","GSM8K",avg]], [
    (dict(model=models[0], method="FP16 baseline (full model)", effective_bits="16.00"), "35.46 4.39 74.34 66.57 45.19"),
    (dict(model=models[0], method="RTN W2 (GS64)", effective_bits="2.25"), "9.75 0.64 47.72 6.14 16.06"),
    (dict(model=models[0], method="RTN W2 (GS64) + Q2F (K=64)", effective_bits="2.25"), "35.65 4.61 74.22 66.86 45.34"),
    (dict(model=models[0], method="VGMP + FT", effective_bits="2.19"), "32.48 3.53 46.76 24.94 26.93"),
    (dict(model=models[0], method="VGMP + FT + Q2F (K=128)", effective_bits="2.19"), "38.02 6.65 75.78 63.00 45.86"),
    (dict(model=models[1], method="FP16 baseline (full model)", effective_bits="16.00"), "41.65 18.33 83.21 80.67 55.97"),
    (dict(model=models[1], method="RTN W2 (GS64)", effective_bits="2.25"), "12.01 0.11 65.35 22.67 25.04"),
    (dict(model=models[1], method="RTN W2 (GS64) + Q2F (K=64)", effective_bits="2.25"), "41.57 19.51 83.57 80.36 56.25"),
    (dict(model=models[1], method="VGMP + FT", effective_bits="2.14"), "39.20 14.68 76.37 78.46 52.18"),
    (dict(model=models[1], method="VGMP + FT + Q2F (K=128)", effective_bits="2.14"), "41.80 19.94 82.97 79.52 56.06"),
    (dict(model=models[2], method="FP16 baseline (full model)", effective_bits="16.00"), "66.31 49.62 88.85 92.57 74.34"),
    (dict(model=models[2], method="RTN W2 (GS64)", effective_bits="2.25"), "38.46 20.04 66.79 89.61 53.73"),
    (dict(model=models[2], method="RTN W2 (GS64) + Q2F (K=64)", effective_bits="2.25"), "66.64 48.77 88.84 91.66 73.98"),
    (dict(model=models[2], method="VGMP + FT", effective_bits="2.16"), "65.23 37.83 68.58 78.69 62.58"),
    (dict(model=models[2], method="VGMP + FT + Q2F (K=128)", effective_bits="2.16"), "66.58 48.56 88.37 92.57 74.02"),
], metric="accuracy",unit="%",direction="higher", protocol="Stochastic decoding", notes="Bits refer to LM-head. Quantized heads use FP16 decoder and INT8 input embeddings.")
table(8, "Table 3", [dict(model=m) for m in models], [
    (dict(method="RTN W4 (PC)", effective_bits="4.00"), "43.53 50.49 74.65"),
    (dict(method="GPTQ W2 (GS64)", effective_bits="2.25"), "19.14 28.67 68.30"),
    (dict(method="QuIP# (E8P + FT)", effective_bits="2.00"), "42.50 55.24 73.26"),
    (dict(method="RTN W2 (GS64) + Q2F", effective_bits="2.25"), "45.34 56.25 73.98"),
    (dict(method="VGMP + FT + Q2F", effective_bits="2.14–2.19"), "45.86 56.06 74.02"),
], benchmark=avg, metric="accuracy", unit="%",direction="higher",notes="Bits refer to LM-head.")
table(9, "Table 4", [dict(benchmark="NPU graph",metric="memory",unit="MiB",direction="lower"),
    dict(benchmark=avg,metric="accuracy",unit="%"),dict(benchmark="On-device generation",metric="throughput",unit="tokens/s")], [
    (dict(method="8-bit"), ["743.51","23.56","59.91 ± 0.85"]),
    (dict(method="4-bit"), ["617.69","23.17","67.39 ± 1.21"]),
    (dict(method="2-bit"), ["554.71","6.40","72.41 ± 0.67"]),
    (dict(method="VGMP + FT"), ["560.60","21.25","72.03 ± 0.69"]),
    (dict(method="VGMP + FT + Q2F (K = 32)"), ["561.07","23.04","71.67 ± 0.67"]),
    (dict(method="VGMP + FT + Q2F (K = 64)"), ["561.07","23.53","71.63 ± 0.68"]),
    (dict(method="VGMP + FT + Q2F (K = 128)"), ["561.07","23.99","71.34 ± 0.54"]),
], model="Llama3.2-1B-Instruct",direction="higher",hardware="Snapdragon 8 Elite Gen 5",protocol="4-bit per-channel decoder, INT8 embeddings. TPS mean ± SD of five 2500-token runs.")
coverage("Tables 1–4 including device measurements and throughput uncertainty. Excludes kernel type symbols, figures and supplementary data.")
