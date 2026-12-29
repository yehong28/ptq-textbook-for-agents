# KBVQ-MoE: KLT-guided SVD with Bias-Corrected Vector Quantization for MoE Large Language Models
w2 = dict(benchmark="WikiText2", metric="perplexity", direction="lower")
avg = dict(benchmark="7 zero-shot tasks", metric="average accuracy", direction="higher", shots="0")
tasks = [w2] + [dict(benchmark=x, metric="accuracy", direction="higher", shots="0")
                for x in ["ARC-E", "ARC-C", "HellaSwag", "PIQA", "Winogrande"]]
table(8, "Table 1", [dict(c, model=m) for m in ["Qwen1.5-MoE-A2.7B","Qwen3-30B-A3B","Mixtral-8x7B","DeepseekV2-Lite"] for c in [w2,avg]], [
    (dict(method="FP16", weight_bits="16"), "7.22 68.07 8.70 70.24 3.88 78.57 5.92 70.68"),
    (dict(method="RTN", weight_bits="2"), "638509 25.64 765922 25.89 274952 25.27 174653 25.12"),
    (dict(method="GPTQ", weight_bits="2"), "12.69 49.07 438.42 33.06 5.69 67.56 8.49 58.04"),
    (dict(method="MoeQuant", weight_bits="2"), "583542 34.64 37465 28.94 13.43 40.16 25893 25.59"),
    (dict(method="VQ", weight_bits="2"), "26.95 47.84 115.30 30.61 5.99 59.22 10.96 49.85"),
    (dict(method="KBVQ-MoE", weight_bits="2"), "9.61 62.78 11.87 63.37 5.39 75.69 7.94 63.10"),
    (dict(method="RTN", weight_bits="3"), "116689 25.68 68657 25.84 45136 25.80 97.75 33.32"),
    (dict(method="GPTQ", weight_bits="3"), "7.58 66.36 11.32 63.51 4.17 77.43 6.98 68.89"),
    (dict(method="MoeQuant", weight_bits="3"), "7.87 66.79 24.85 37.32 5.45 72.21 7.52 66.34"),
    (dict(method="VQ", weight_bits="3"), "11.47 55.94 18.72 52.06 5.52 73.98 7.94 62.26"),
    (dict(method="KBVQ-MoE", weight_bits="3"), "7.74 67.99 9.26 69.09 4.07 78.35 6.95 68.73"),
], evaluator="LM-Evaluation-Harness")
table(8, "Table 2", tasks, [
    (dict(method="FP16", weight_bits="16"), "8.70 79.25 56.40 59.60 80.30 70.48"),
    (dict(method="VQ", weight_bits="3"), "18.72 57.83 40.87 63.23 71.82 57.70"),
    (dict(method="VQ + IDRE", weight_bits="3"), "11.67 71.35 50.55 73.51 77.75 66.92"),
    (dict(method="VQ + BCOS", weight_bits="3"), "14.32 65.49 47.33 68.37 75.52 60.42"),
    (dict(method="VQ + IDRE + BCOS", weight_bits="3"), "9.26 77.27 53.24 75.53 78.89 70.01"),
], model="Qwen3-30B-A3B")
table(8, "Table 3", tasks, [
    (dict(method="SVD+VQ"), "14.03 68.21 43.59 67.32 76.60 66.80"),
    (dict(method="KLT-SVD+VQ"), "11.87 70.33 47.61 67.49 76.66 66.46"),
], model="Qwen1.5-MoE-A2.7B", weight_bits="2")
table(9, "Table 4", [w2], [
    (dict(protocol="k/n = 0.0", effective_bits="2.01"), "15.30"),
    (dict(protocol="k/n = 1/128", effective_bits="2.08"), "11.87"),
    (dict(protocol="k/n = 1/64", effective_bits="2.11"), "11.30"),
    (dict(protocol="k/n = 1/32", effective_bits="2.20"), "11.01"),
], model="Qwen3-30B-A3B", method="KBVQ-MoE")
table(9, "Table 5", [dict(protocol=p, **w2) for p in ["Base","IDRE","BCOS","IDRE + BCOS"]], [
    (dict(method="GPTVQ", notes="Caption says 2 bits but text says 3 bits for GPTVQ."), "12.88 11.03 11.97 9.43"),
    (dict(method="VPTQ", weight_bits="2"), "10.17 9.21 9.77 8.78"),
], model="Qwen1.5-MoE-A2.7B")
table(9, "Table 6", [dict(method="BF16", metric="Decoder speed"),dict(method="Quantized",metric="Decoder speed"),
        dict(method="Quantized",metric="Speedup",unit="×")], [
    (dict(model="Qwen1.5-MoE-A2.7B"), "22.31 35.24 1.58"),
    (dict(model="Qwen3-30B-A3B"), "10.85 17.37 1.60"),
], benchmark="Decoding", unit="tokens/s", protocol="1k input tokens", direction="higher")
coverage("Tables 1–6. The nominal precision of GPTVQ in Table 5 conflicts with the prose and is left unspecified.")
