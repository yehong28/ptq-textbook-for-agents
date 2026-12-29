# Optimizing Large Language Model Training Using FP4 Quantization
table(5, "Table 1", [
    dict(metric="cosine similarity", direction="higher", unit="%"),
    dict(metric="MSE", direction="lower"),
    dict(metric="SNR", direction="higher"),
], [
    (dict(method="No clamp"), "92.19 0.1055 8.31"),
    (dict(method="Clamp without compensation", protocol="Quantile 99.9"), "98.83 0.0366 14.25"),
    (dict(method="Clamp and compensate", protocol="Quantile 99.9"), "99.61 0.0245 15.31"),
    (dict(method="Clamp and compensate", protocol="Quantile 99"), "100 0.0099 18.38"),
    (dict(method="Clamp and compensate", protocol="Quantile 97"), "100 0.0068 20.88"),
], benchmark="Quantized vs original activation tensors", model="LLaMA 1.3B", training="Mean over 30,000 training iterations")
table(6, "Table 2", [dict(benchmark=b) for b in "Average PiQA Hellaswag ObQA Arc-C Arc-E BoolQ LogiQA SciQ Lambada".split()], [
    (dict(method="BF16", model="LLaMA 1.3B", format="BF16"), "53.23 71.11 50.80 36.60 36.69 68.60 57.83 30.26 83.30 43.84"),
    (dict(method="FP4(Ours)", model="LLaMA 1.3B", format="FP4"), "53.13 70.89 50.82 36.20 36.86 67.47 58.23 29.49 83.90 44.30"),
    (dict(method="BF16", model="LLaMA 7B", format="BF16"), "53.87 71.22 52.03 37.40 38.99 67.47 60.55 27.65 85.00 44.56"),
    (dict(method="FP4(Ours)", model="LLaMA 7B", format="FP4"), "54.42 71.87 52.97 38.40 39.85 67.97 62.20 27.96 84.70 43.88"),
    (dict(method="BF16", model="LLaMA 13B", format="BF16"), "54.44 72.80 53.56 38.60 38.82 67.97 57.40 29.65 86.30 44.87"),
    (dict(method="FP4(Ours)", model="LLaMA 13B", format="FP4"), "54.95 73.78 54.12 39.60 39.68 67.89 55.90 30.88 85.80 46.89"),
], metric="accuracy", shots="0", evaluator="lm-evaluation-harness", direction="higher", training="Pretraining, 100B tokens")
table(6, "Table 3", [dict(benchmark=b) for b in ["Average", "Lambada OpenAI", "Lambada standard", "Pile 10k", "Wikitext"]], [
    (dict(method="BF16", model="LLaMA 1.3B", format="BF16"), "37.38 14.98 25.10 82.77 26.65"),
    (dict(method="FP4(Ours)", model="LLaMA 1.3B", format="FP4"), "36.86 15.33 23.07 82.52 26.51"),
    (dict(method="BF16", model="LLaMA 7B", format="BF16"), "35.06 14.34 23.33 77.72 24.86"),
    (dict(method="FP4(Ours)", model="LLaMA 7B", format="FP4"), "35.62 14.29 24.42 78.42 25.36"),
    (dict(method="BF16", model="LLaMA 13B", format="BF16"), "33.69 12.42 22.45 75.06 24.81"),
    (dict(method="FP4(Ours)", model="LLaMA 13B", format="FP4"), "33.99 13.67 21.62 75.84 24.83"),
], metric="perplexity", direction="lower", training="Pretraining, 100B tokens")
coverage("Main-body Tables 1–3. Format describes training precision. Excludes training curves, text-only loss values and appendices.")
