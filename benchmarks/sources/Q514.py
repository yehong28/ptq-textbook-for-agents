# Q514 | 70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)

table(
    7, "Table 1",
    [
        {"metric": "Original size","unit": "GB"},
        {"metric": "DF11 size","unit": "GB"},
        {"metric": "Compression ratio","unit": "%"},
        {"metric": "Average bit width","unit": "bits"},
    ],
    [
        ({"model": "Llama 3.1 8B Instruct"}, "16.06 10.90 67.84% 10.85"),
        ({"model": "Llama 3.3 70B Instruct"}, "141.11 95.40 67.61% 10.82"),
        ({"model": "Llama 3.1 405B Instruct"}, "811.71 551.22 67.91% 10.87"),
        ({"model": "Qwen 3 14B"}, "29.54 20.14 68.17% 10.91"),
        ({"model": "QwQ 32B"}, "65.53 44.65 68.14% 10.90"),
        ({"model": "Mistral Nemo Instruct"}, "24.50 16.59 67.74% 10.84"),
        ({"model": "Mistral Small 3"}, "47.14 31.86 67.58% 10.81"),
        ({"model": "Phi 4 Reasoning Plus"}, "29.32 19.83 67.64% 10.82"),
        ({"model": "DeepSeek R1 Distill Llama 8B"}, "16.06 10.89 67.81% 10.85"),
        ({"model": "FLUX.1 dev"}, "23.80 16.33 68.61% 10.98"),
        ({"model": "FLUX.1 schnell"}, "23.78 16.31 68.58% 10.97"),
        ({"model": "Stable Diffusion 3.5 Large"}, "16.29 11.33 69.52% 11.12"),
    ],
    method="DF11",
    benchmark="Model storage",
    notes="Lossless BF16 encoding.",
)

table(
    7, "Table 2",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher"},
        {"benchmark": "TruthfulQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WikiText","metric": "Word perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Word perplexity","direction": "lower"},
    ],
    [
        ({"method": "BF16"}, "68.010±0.375 36.965±1.690 8.649 21.677"),
        ({"method": "DF11 (Ours)"}, "68.010±0.375 36.965±1.690 8.649 21.677"),
    ],
    model="Llama 3.1 8B Instruct",
    evaluator="lm_evaluation_harness",
)

table(
    8, "Table 3",
    [
        {"metric": "Peak GPU memory","unit": "GB","direction": "lower"},
        {"metric": "Generation time","unit": "s","direction": "lower"},
    ],
    [
        ({"model": "Stable Diffusion 3.5 Large","method": "BF16"}, "16.44 66.36±0.13"),
        ({"model": "Stable Diffusion 3.5 Large","method": "DF11 (Ours)"}, "11.78 69.08±0.11"),
        ({"model": "FLUX.1 dev","method": "BF16"}, "23.15 74.41±0.15"),
        ({"model": "FLUX.1 dev","method": "DF11 (Ours)"}, "16.72 78.53±0.18"),
    ],
    benchmark="Text-to-image generation",
    hardware="Single A5000 GPU",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7), Table 3 (p. 8). DF11 is a lossless format. The accuracy, file size and diffusion timing panels retain the BF16 controls. Throughput figures are omitted. Other tables, figures and appendix results remain outside this extraction.")
