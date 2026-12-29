# SLiM: One-shot Quantization and Sparsity with Low-rank Approximation for LLM Weight Compression
acc = dict(benchmark="MMLU, Piqa, Arc-Easy, Arc-Challenge, WinoGrande, OpenBookQA", shots="0",
           metric="average accuracy", evaluator="Language Model Evaluation Harness", direction="higher")
models = [dict(model="OPT-" + n) for n in ("125M", "350M", "1.3B", "2.7B", "6.7B", "13B")]
llama = [dict(model="LLaMA-2-" + n) for n in ("7B", "13B")]
table(8, "Table 1", models + llama, [
    (dict(method="Dense"), "35.9 37.1 43.4 45.5 48.3 48.7 56.6 60.8"),
    (dict(method="Magnitude / Group AbsMax", protocol="2:4 Sparsity", weight_bits="4"), "32.19 31.94 33.82 33.43 34.81 34.68 44.64 44.18"),
    (dict(method="SparseGPT / Group OPTQ", protocol="2:4 Sparsity", weight_bits="4"), "33.70 33.38 38.75 40.15 44.32 45.64 45.49 51.05"),
    (dict(method="Wanda / Best Method∗", protocol="2:4 Sparsity", weight_bits="4", notes="Best of Group AbsMax, AWQ, OmniQuant and AffineQuant."), "33.39 32.79 38.43 40.00 43.41 44.07 44.86 48.94"),
    (dict(method="JSQ / JSQ", protocol="2:4 Sparsity", weight_bits="4"), "32.30 31.84 35.23 32.89 38.06 37.24 44.80 50.20"),
    (dict(method="L2QER / Group AbsMax", protocol="2:4 Sparsity", weight_bits="4"), "33.34 31.68 36.68 38.11 41.37 OOM 43.77 OOM"),
    (dict(method="Naive-LoRA / SLIM-QuantW", protocol="2:4 Sparsity", weight_bits="4"), "34.28 33.38 38.36 41.21 44.91 45.25 48.45 51.94"),
    (dict(method="SLIM-LoRA / SLIM-QuantW", protocol="2:4 Sparsity", weight_bits="4"), "34.62 34.36 40.61 42.73 45.99 46.09 51.15 54.94"),
    (dict(method="SLIM-LoRAQ / SLIM-QuantW", protocol="2:4 Sparsity", weight_bits="4"), "34.43 34.30 40.11 42.37 46.33 46.24 51.02 53.55"),
    (dict(method="Magnitude / Group AbsMax", protocol="50% Unstructured", weight_bits="4"), "33.34 33.51 32.12 39.90 36.44 32.33 47.03 51.04"),
    (dict(method="SparseGPT / OPTQ", protocol="50% Unstructured", weight_bits="4"), "35.10 35.13 38.72 43.43 46.97 47.38 51.09 55.94"),
    (dict(method="Wanda / Best Method∗", protocol="50% Unstructured", weight_bits="4", notes="Best of Group AbsMax, AWQ, OmniQuant and AffineQuant."), "35.11 33.89 41.02 42.89 46.52 46.84 53.62 56.76"),
    (dict(method="JSQ / JSQ", protocol="50% Unstructured", weight_bits="4"), "32.14 30.34 38.86 35.48 42.75 30.73 52.25 57.00"),
    (dict(method="L2QER / Group AbsMax", protocol="50% Unstructured", weight_bits="4"), "34.45 34.45 38.38 41.28 45.08 OOM 50.60 OOM"),
    (dict(method="Naive-LoRA / SLIM-QuantW", protocol="50% Unstructured", weight_bits="4"), "34.77 34.23 40.40 43.37 46.64 47.30 51.52 55.33"),
    (dict(method="SLIM-LoRA / SLIM-QuantW", protocol="50% Unstructured", weight_bits="4"), "35.20 35.32 41.85 43.48 47.08 47.96 54.26 57.85"),
    (dict(method="SLIM-LoRAQ / SLIM-QuantW", protocol="50% Unstructured", weight_bits="4"), "35.35 35.13 41.74 43.63 47.16 47.86 54.18 57.33"),
], **acc)
table(8, "Table 2", llama, [
    (dict(method="Dense"), "56.6 60.8"),
    (dict(method="Naive-LoRA + FT / SLIM-QuantW", protocol="50% 2:4", training="Fine-tuning"), "50.89 55.70"),
    (dict(method="SLIM-LoRA + FT / SLIM-QuantW", protocol="50% 2:4", training="Fine-tuning"), "52.12 56.60"),
    (dict(method="SLIM-LoRAQ + FT / SLIM-QuantW", protocol="50% 2:4", training="Fine-tuning"), "48.31 56.50"),
    (dict(method="Naive-LoRA + FT / SLIM-QuantW", protocol="50% Unstructured", training="Fine-tuning"), "52.90 57.08"),
    (dict(method="SLIM-LoRA + FT / SLIM-QuantW", protocol="50% Unstructured", training="Fine-tuning"), "54.69 57.96"),
    (dict(method="SLIM-LoRAQ + FT / SLIM-QuantW", protocol="50% Unstructured", training="Fine-tuning"), "53.57 57.78"),
], **acc)
table(8, "Table 3", [acc, dict(benchmark="WikiText2", metric="perplexity", direction="lower")], [
    (dict(method="Dense", protocol="Dense"), "56.6 5.47"),
    (dict(method="MaskLLM", protocol="MaskLLM 2:4"), "49.7 7.3"),
    (dict(method="Naive-LoRA", protocol="MaskLLM 2:4"), "52.3 6.6"),
    (dict(method="SLIM-LoRA", protocol="MaskLLM 2:4"), "52.2 7.0"),
    (dict(method="Naive-LoRA + FT", protocol="MaskLLM 2:4"), "52.6 6.6"),
    (dict(method="SLIM-LoRA + FT", protocol="MaskLLM 2:4"), "52.9 6.6"),
    (dict(method="MaskLLM / Group AbsMax", protocol="MaskLLM 2:4"), "49.2 7.6"),
    (dict(method="Naive-LoRA / SLIM-Quant", protocol="MaskLLM 2:4"), "50.5 7.3"),
    (dict(method="SLIM-LoRA / SLIM-Quant", protocol="MaskLLM 2:4"), "51.4 7.5"),
    (dict(method="Naive-LoRA + FT / SLIM-Quant", protocol="MaskLLM 2:4"), "51.2 6.9"),
    (dict(method="SLIM-LoRA + FT / SLIM-Quant", protocol="MaskLLM 2:4"), "52.1 6.8"),
], model="LLaMA-2-7B")
coverage("Main-body Tables 1–3. The six-task accuracy is the published aggregate. Table 1 reports a best-of-four quantizer for Wanda and includes OOM entries. Tables 2–3 do not repeat a weight width. Excludes figures and appendices.")
