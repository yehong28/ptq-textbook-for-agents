# arXiv | 2602.07596

table(
    7, "Table 1",
    [
        {"model": "LLaMA-2-7B"},
        {"model": "LLaMA-2-13B"},
        {"model": "LLaMA-2-70B"},
    ],
    [
        ({"method": "FP16"}, "5.47 4.88 3.31"),
        ({"method": "RTN","weight_bits": "2","group_size": "64"}, "431.97 26.22 10.31"),
        ({"method": "RTN","weight_bits": "3","group_size": "128"}, "6.66 5.51 3.97"),
        ({"method": "RTN","weight_bits": "4","group_size": "128"}, "5.72 4.98 3.46"),
        ({"method": "GPTQ","weight_bits": "2","group_size": "64"}, "20.85 22.44 NAN"),
        ({"method": "GPTQ","weight_bits": "3","group_size": "128"}, "6.29 5.42 3.85"),
        ({"method": "GPTQ","weight_bits": "4","group_size": "128"}, "5.61 4.98 3.42"),
        ({"method": "AWQ","weight_bits": "2","group_size": "64"}, "2.1e5 1.2e5 -"),
        ({"method": "AWQ","weight_bits": "3","group_size": "128"}, "6.24 5.32 -"),
        ({"method": "AWQ","weight_bits": "4","group_size": "128"}, "5.62 4.97 -"),
        ({"method": "OmniQuant","weight_bits": "2","group_size": "64"}, "9.62 7.56 6.11"),
        ({"method": "OmniQuant","weight_bits": "3","group_size": "128"}, "6.03 5.28 3.78"),
        ({"method": "OmniQuant","weight_bits": "4","group_size": "128"}, "5.58 4.95 3.40"),
        ({"method": "SpinQuant","weight_bits": "2","group_size": "64"}, "21.83 10.17 -"),
        ({"method": "SpinQuant","weight_bits": "3","group_size": "128"}, "6.01 5.29 -"),
        ({"method": "SpinQuant","weight_bits": "4","group_size": "128"}, "5.56 4.96 -"),
        ({"method": "MagR","weight_bits": "2","group_size": "64"}, "11.11 9.66 5.73"),
        ({"method": "MagR","weight_bits": "3","group_size": "128"}, "6.00 5.23 3.71"),
        ({"method": "MagR","weight_bits": "4","group_size": "128"}, "5.61 4.96 3.43"),
        ({"method": "Astro","weight_bits": "2","group_size": "64"}, "8.98 7.43 5.20"),
        ({"method": "Astro","weight_bits": "3","group_size": "128"}, "5.95 5.20 3.69"),
        ({"method": "Astro","weight_bits": "4","group_size": "128"}, "5.56 4.94 3.38"),
    ],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
)

table(
    8, "Table 2",
    [
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5","split": "STEM"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5","split": "Human."},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5","split": "Social"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "5","split": "Other"},
        {"benchmark": "TriviaQA","metric": "Score","shots": "5","direction": "higher"},
        {"benchmark": "NQ","metric": "Score","shots": "5","direction": "higher"},
        {"benchmark": "ARC-C","metric": "Score","shots": "0","direction": "higher"},
        {"benchmark": "ARC-E","metric": "Score","shots": "0","direction": "higher"},
        {"benchmark": "HellaS.","metric": "Score","shots": "0","direction": "higher"},
    ],
    [
        ({"model": "LLaMA-2-7B","method": "fp16"}, "45.9 37.4 43.0 51.9 53.2 64.4 26.7 45.1 73.8 76.2"),
        ({"model": "LLaMA-2-7B","method": "OmniQuant"}, "39.8 33.9 36.9 43.3 46.9 54.4 20.4 42.2 71.1 73.4"),
        ({"model": "LLaMA-2-7B","method": "MagR"}, "37.3 31.8 34.5 40.7 43.3 55.3 20.4 40.5 69.7 70.2"),
        ({"model": "LLaMA-2-7B","method": "Astro"}, "40.5 32.6 38.2 45.0 47.6 55.9 20.5 43.3 71.2 72.2"),
        ({"model": "LLaMA-2-13B","method": "fp16"}, "55.4 44.4 53.8 63.5 61.3 70.4 30.8 48.8 76.6 79.7"),
        ({"model": "LLaMA-2-13B","method": "OmniQuant"}, "51.0 42.8 47.5 58.8 56.9 64.5 25.5 46.5 73.4 76.9"),
        ({"model": "LLaMA-2-13B","method": "MagR"}, "51.2 42.2 48.5 58.3 57.3 65.2 26.5 47.4 75.6 74.2"),
        ({"model": "LLaMA-2-13B","method": "Astro"}, "52.2 43.1 48.5 60.4 58.8 66.6 26.5 46.2 74.7 76.2"),
        ({"model": "LLaMA-2-70B","method": "fp16"}, "69.2 58.3 65.2 80.5 75.2 80.0 38.8 57.2 79.5 84.4"),
        ({"model": "LLaMA-2-70B","method": "OmniQuant"}, "67.3 55.2 64.1 78.5 73.1 76.8 36.1 54.3 78.5 83.1"),
        ({"model": "LLaMA-2-70B","method": "MagR"}, "66.1 53.9 63.0 77.0 72.4 77.5 35.7 56.2 79.5 81.1"),
        ({"model": "LLaMA-2-70B","method": "Astro"}, "66.9 54.7 64.2 77.9 72.2 77.5 35.8 54.8 79.3 81.7"),
    ],

)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8). Table 1 repeats identical FP16 scores across budgets, retained once per model. Several baseline results are credited to Shao et al. The regularization ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
