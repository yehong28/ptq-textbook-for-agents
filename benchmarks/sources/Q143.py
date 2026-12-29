# RoSTE: An Efficient Quantization-Aware Supervised Fine-Tuning Approach for Large Language Models
def config(method, model, full, data):
    d = dict(model=model, method=method)
    if method != "Base":
        d.update(training=data)
    if method in ["Base", "SFT"]:
        d.update(format=full)
    else:
        d.update(format="W4A4KV4", weight_bits="4", activation_bits="4", kv_bits="4")
    return d


table(8, "Table 1", [dict(metric=m) for m in ("ROUGE-1", "ROUGE-2", "ROUGE-L", "ROUGE-LSum", "ROUGE (Avg.)")], [
    (config("Base", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "28.81 9.45 22.29 22.91 20.87"),
    (config("SFT", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "33.69 12.60 26.27 26.31 24.72"),
    (config("RTN", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "7.42 0.06 6.53 6.56 5.14"),
    (config("GPTQ", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "8.16 0.08 7.06 7.60 5.73"),
    (config("QuaRot", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "11.70 0.23 8.52 9.39 7.46"),
    (config("SpinQuant", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "8.61 0.10 8.10 8.07 6.22"),
    (config("STE", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "28.91 9.07 22.30 22.33 20.65"),
    (config("RoSTE", "Pythia-6.9B", "FP16", "Reddit TL;DR"), "32.60 11.54 25.25 25.25 23.66"),
    (config("Base", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "32.72 11.82 25.18 25.42 23.79"),
    (config("SFT", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "34.75 13.59 27.56 27.58 25.87"),
    (config("RTN", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "1.07 0.00 1.01 1.01 0.77"),
    (config("GPTQ", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "0.72 0.00 0.69 0.69 0.53"),
    (config("QuaRot", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "7.21 0.10 5.93 5.93 4.79"),
    (config("SpinQuant", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "6.87 0.29 5.97 6.12 4.81"),
    (config("STE", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "30.86 10.16 23.73 23.73 22.12"),
    (config("RoSTE", "Qwen2.5-7B", "BF16", "Reddit TL;DR"), "34.01 12.89 26.74 26.74 25.10"),
], benchmark="Reddit TL;DR", direction="higher")
table(9, "Table 2", [dict(benchmark=b) for b in "TruthfulQA MMLU-Pro BigBenchHard AGIEval GSM8K Math Avg.".split()], [
    (config("Base", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "28.51 19.57 62.26 30.16 56.86 18.20 35.92"),
    (config("SFT", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "31.82 33.07 65.67 34.86 64.89 22.66 42.16"),
    (config("RTN", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "23.01 0 0 17.03 1.03 0 6.85"),
    (config("GPTQ", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "25.34 0.02 2.55 16.48 2.05 0 7.74"),
    (config("QuaRot", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "27.66 21.53 47.69 29.05 37.91 6.90 28.46"),
    (config("SpinQuant", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "26.19 21.58 49.56 28.50 38.36 10.56 29.13"),
    (config("STE", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "26.68 9.13 24.58 17.63 22.82 1.90 17.14"),
    (config("RoSTE", "Llama 3.1 8B", "BF16", "Tulu 3 SFT mixture"), "26.44 25.12 52.00 30.11 44.50 11.94 31.69"),
], metric="accuracy", direction="higher")
table(9, "Table 3", [dict(metric="ROUGE (Avg.)")], [
    (dict(method="No Rotation"), "22.37"),
    (dict(method="Complete Rotation"), "13.09"),
    (dict(method="RoSTE (Adaptive Rotation)"), "23.07"),
], model="Pythia 1B", benchmark="Reddit TL;DR", training="STE", direction="higher", weight_bits="4", activation_bits="4", kv_bits="4")
coverage("Main-body Tables 1–3. Distinguishes Pythia 1B rotation ablation from the 6.9B main experiment. Excludes figures and appendices.")
