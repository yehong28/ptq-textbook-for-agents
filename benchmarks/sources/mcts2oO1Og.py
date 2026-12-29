# Pinpoint Quantization: A Mechanistic Account of Tail-Capability Failures in Quantized LLMs
settings = dict(evaluator="OpenCompass", hardware="NVIDIA A100 80GB")
tasks = "MMLU ARC-Challenge ARC-Easy GPQA-Diamond AlpacaEval-2.0 IFEval GSM8k TriviaQA WinoGrande LiveCodeBench HumanEval T-Eval BELEBELE MGSM Multi-IF MMMLU LongBenchV2 RULER-128k".split()
columns = [dict(benchmark=b) for b in tasks + ["18-benchmark average"]]
fp = dict(method="FP16", weight_bits="16")
int4 = dict(method="Uniform INT4", weight_bits="4")
q235 = dict(method="PinQ", model="Qwen3-235B-A22B", effective_bits="3.3")
q30 = dict(method="PinQ", model="Qwen3-30B-A3B", effective_bits="3.5")
q4 = dict(method="PinQ", model="Qwen3-4B", effective_bits="3.8")
table(8, "Table 3", columns, [
    (dict(fp, model=q235["model"]), "88.7 86.1 92.8 60.3 89.4 88.5 91.0 76.5 80.0 73.2 94.6 90.7 80.5 77.4 83.9 84.7 35.0 61.6 79.7"),
    (dict(int4, model=q235["model"]), "88.2 84.3 92.0 57.3 86.6 87.1 88.7 73.8 79.6 72.5 94.2 90.7 79.4 76.3 83.0 83.8 34.3 61.6 78.5"),
    (q235, "88.6 85.1 91.8 62.6 87.5 88.2 90.0 75.9 79.9 74.5 94.8 90.6 79.9 78.4 84.0 84.5 33.0 61.7 79.5"),
    (dict(fp, model=q30["model"]), "85.0 83.1 89.4 56.2 68.5 84.1 89.8 63.7 77.0 48.5 93.8 88.9 75.6 70.4 77.7 80.2 30.2 58.4 73.4"),
    (dict(int4, model=q30["model"]), "84.4 82.5 89.1 54.2 68.7 81.2 88.8 60.7 76.1 47.9 92.0 87.0 74.9 72.0 76.2 79.4 29.8 57.9 72.4"),
    (q30, "84.1 84.5 90.0 59.4 68.6 82.1 89.7 61.8 76.7 48.3 91.4 88.7 75.9 71.6 77.2 79.7 30.4 58.6 73.3"),
    (dict(fp, model=q4["model"]), "74.8 75.6 84.3 36.9 59.3 87.2 89.8 41.9 66.8 58.5 87.2 88.8 66.5 62.0 77.4 69.2 20.5 71.6 67.7"),
    (dict(int4, model=q4["model"]), "72.2 69.8 83.3 34.2 58.2 87.0 87.6 39.1 64.7 52.2 83.5 87.6 62.4 58.0 73.4 66.5 18.9 65.3 64.7"),
    (q4, "74.0 75.0 84.5 35.3 58.8 87.3 88.9 40.2 65.8 57.8 87.2 88.6 66.2 60.5 76.8 68.5 20.7 70.3 67.0"),
], metric="score", direction="higher", **settings)
table(8, "Table 3", columns, [
    (q235, "-0.1 -1.0 -1.0 +2.3 -1.9 -0.3 -1.0 -0.6 -0.1 +1.3 +0.2 -0.1 -0.6 +1.0 +0.1 -0.2 -2.0 +0.1 -0.2"),
    (q30, "-0.9 +1.4 +0.6 +3.2 +0.1 -2.0 -0.2 -1.9 -0.3 -0.2 -2.4 -0.2 +0.3 +1.2 -0.5 -0.5 +0.2 +0.2 -0.1"),
    (q4, "-0.8 -0.6 +0.2 -1.6 -0.5 +0.1 -0.9 -1.7 -1.0 -0.7 +0.0 -0.2 -0.3 -1.5 -0.6 -0.7 +0.2 -1.3 -0.7"),
], metric="reported gap vs FP16", direction="higher", **settings)

table(9, "Table 4", [dict(benchmark=b) for b in ["MMLU", "GSM8K", "ARC-E", "ARC-C", "WinoGrande", "Average"]], [
    (dict(fp, effective_bits="16", mixed_precision="No"), "66.51 73.46 81.02 52.99 78.67 70.53"),
    (dict(method="GPTQ", effective_bits="3.00", mixed_precision="No"), "56.30 51.96 74.90 42.47 74.58 60.04"),
    (dict(method="HQQ", effective_bits="3.25", mixed_precision="Yes"), "55.23 47.98 77.04 42.98 68.55 58.36"),
    (dict(method="AQLM", effective_bits="3.27", mixed_precision="Yes"), "58.72 50.87 77.10 45.90 76.26 61.77"),
    (dict(method="SqueezeLLM", effective_bits="3.15", mixed_precision="Yes"), "59.66 49.99 77.12 45.93 76.27 61.79"),
    (dict(method="HIGGS", effective_bits="3.25", mixed_precision="Yes"), "61.77 50.75 78.97 47.60 70.33 61.88"),
    (dict(method="SpQR", effective_bits="3.14", mixed_precision="Yes"), "58.65 54.99 76.45 44.89 75.06 62.01"),
    (dict(method="SliM-LLM", effective_bits="3.125", mixed_precision="Yes"), "61.95 66.24 78.63 45.29 75.74 65.57"),
    (dict(method="TACQ", effective_bits="3.12", mixed_precision="Yes"), "61.97 67.07 79.38 46.03 72.33 65.36"),
    (dict(method="PinQ", effective_bits="3.10", mixed_precision="Yes"), "63.89 70.22 78.92 48.94 77.83 67.96"),
], model="Llama3-8B-Instruct", metric="accuracy", direction="higher", **settings)

ablation = [dict(benchmark="MMLU", metric="score", direction="higher"), dict(benchmark="C4", metric="perplexity", direction="lower")]
table(9, "Table 5", ablation, [
    (dict(method="GPTQ", effective_bits="4.0", protocol="Quantizer compatibility"), "73.92 16.17"),
    (dict(method="GPTQ + PinQ", effective_bits="4.0", protocol="Quantizer compatibility"), "74.62 15.93"),
    (dict(method="MinMax", effective_bits="4.0", protocol="Quantizer compatibility"), "72.15 17.12"),
    (dict(method="MinMax + PinQ", effective_bits="4.0", protocol="Quantizer compatibility"), "74.19 16.04"),
    (dict(method="PinQ", effective_bits="3.0", protocol="Greedy"), "60.39 20.96"),
    (dict(method="PinQ", effective_bits="3.0", protocol="DP"), "65.73 19.35"),
    (dict(method="PinQ", effective_bits="4.0", protocol="Greedy"), "73.28 16.89"),
    (dict(method="PinQ", effective_bits="4.0", protocol="DP"), "74.19 16.04"),
    (dict(method="PinQ", protocol="Candidate bits 2,4"), "72.15 17.12"),
    (dict(method="PinQ", protocol="Candidate bits 2,4,8"), "73.48 16.38"),
    (dict(method="PinQ", protocol="Candidate bits 2,3,4,8"), "73.85 16.07"),
    (dict(method="PinQ", protocol="Candidate bits 2,3,4,6,8"), "74.19 16.04"),
], model="Qwen3-4B", **settings)
coverage("Main Tables 3–5 including printed Table 3 gaps and all three ablations. Mechanism and ranking diagnostics in Tables 1–2, parenthetical deltas in Table 5, figures and appendix excluded.")
