# arXiv | 2510.10618

table(
    7, "Table 1",
    [
        {"benchmark": "Language modeling (WikiText2 and PTB)","metric": "Perplexity","direction": "lower","model": "LLaMA3-8B"},
        {"benchmark": "Commonsense reasoning","metric": "Accuracy","direction": "higher","model": "LLaMA3-8B"},
        {"benchmark": "Mathematical problem solving","metric": "Accuracy","direction": "higher","model": "LLaMA3-8B"},
        {"benchmark": "Code generation","metric": "Accuracy","direction": "higher","model": "LLaMA3-8B"},
        {"benchmark": "Language modeling (WikiText2 and PTB)","metric": "Perplexity","direction": "lower","model": "Qwen2.5-7B"},
        {"benchmark": "Commonsense reasoning","metric": "Accuracy","direction": "higher","model": "Qwen2.5-7B"},
        {"benchmark": "Mathematical problem solving","metric": "Accuracy","direction": "higher","model": "Qwen2.5-7B"},
        {"benchmark": "Code generation","metric": "Accuracy","direction": "higher","model": "Qwen2.5-7B"},
    ],
    [
        ({"method": "SparseGPT (50%)","calibration": "WikiText"}, "20.15 41.85 19.18 15.34 21.54 42.23 17.85 13.45"),
        ({"method": "SparseGPT (50%)","calibration": "CommonsenseQA"}, "22.42 45.23 17.45 13.76 23.85 46.82 16.24 12.31"),
        ({"method": "SparseGPT (50%)","calibration": "MathQA"}, "23.87 39.62 23.56 14.21 24.72 40.58 22.26 12.87"),
        ({"method": "SparseGPT (50%)","calibration": "CodeQA"}, "23.14 38.95 16.82 19.28 24.15 40.13 15.73 17.46"),
        ({"method": "Wanda (4:8)","calibration": "WikiText"}, "33.41 40.87 18.44 14.72 32.84 40.21 17.32 12.97"),
        ({"method": "Wanda (4:8)","calibration": "CommonsenseQA"}, "35.26 44.36 16.83 13.25 34.96 44.73 15.85 11.84"),
        ({"method": "Wanda (4:8)","calibration": "MathQA"}, "36.82 38.75 22.94 13.86 36.21 38.42 21.74 12.15"),
        ({"method": "Wanda (4:8)","calibration": "CodeQA"}, "36.15 37.94 16.21 18.52 35.92 38.06 15.26 16.82"),
        ({"method": "GPTQ (4-bit)","calibration": "WikiText"}, "16.29 65.23 31.22 34.83 17.22 65.84 35.85 34.03"),
        ({"method": "GPTQ (4-bit)","calibration": "CommonsenseQA"}, "18.54 68.75 28.36 31.42 19.36 71.25 33.75 31.56"),
        ({"method": "GPTQ (4-bit)","calibration": "MathQA"}, "19.87 63.21 36.92 32.18 20.14 64.36 42.36 32.41"),
        ({"method": "GPTQ (4-bit)","calibration": "CodeQA"}, "19.34 62.84 29.75 39.26 19.58 63.78 32.61 42.85"),
        ({"method": "AWQ (4-bit)","calibration": "WikiText"}, "15.86 65.26 36.46 38.71 17.36 66.42 47.34 62.10"),
        ({"method": "AWQ (4-bit)","calibration": "CommonsenseQA"}, "17.23 69.37 34.21 36.22 18.53 72.86 45.21 58.64"),
        ({"method": "AWQ (4-bit)","calibration": "MathQA"}, "18.41 64.15 41.85 35.89 19.25 65.38 54.42 57.21"),
        ({"method": "AWQ (4-bit)","calibration": "CodeQA"}, "18.26 63.92 33.42 44.62 18.95 64.97 43.85 68.73"),
    ],

)

table(
    9, "Table 2",
    [
        {"benchmark": "Language modeling (WikiText2 and PTB)","metric": "Perplexity","direction": "lower","model": "LLaMA3-8B"},
        {"benchmark": "Commonsense reasoning","metric": "Accuracy","direction": "higher","model": "LLaMA3-8B"},
        {"benchmark": "Mathematical problem solving","metric": "Accuracy","direction": "higher","model": "LLaMA3-8B"},
        {"benchmark": "Code generation","metric": "Accuracy","direction": "higher","model": "LLaMA3-8B"},
        {"benchmark": "Language modeling (WikiText2 and PTB)","metric": "Perplexity","direction": "lower","model": "Qwen2.5-7B"},
        {"benchmark": "Commonsense reasoning","metric": "Accuracy","direction": "higher","model": "Qwen2.5-7B"},
        {"benchmark": "Mathematical problem solving","metric": "Accuracy","direction": "higher","model": "Qwen2.5-7B"},
        {"benchmark": "Code generation","metric": "Accuracy","direction": "higher","model": "Qwen2.5-7B"},
    ],
    [
        ({"method": "AWQ (4-bit)","calibration": "WikiText (random)"}, "15.86 65.26 36.46 38.71 17.36 66.42 47.34 62.10"),
        ({"method": "AWQ (4-bit)","calibration": "C4 (random)"}, "15.48 66.21 37.19 39.87 17.00 67.42 48.29 63.72"),
        ({"method": "AWQ (4-bit)","calibration": "SlimPajama (random)"}, "15.55 66.53 37.36 39.48 17.08 67.75 48.46 63.28"),
        ({"method": "AWQ (4-bit)","calibration": "Self-Gen"}, "15.59 67.08 37.51 39.75 17.12 68.04 48.66 63.67"),
        ({"method": "AWQ (4-bit)","calibration": "COLA"}, "15.41 67.42 37.85 40.17 16.95 68.47 49.02 64.15"),
        ({"method": "SparseGPT (50%)","calibration": "WikiText (random)"}, "20.15 41.85 19.18 15.34 21.54 42.23 17.85 13.45"),
        ({"method": "SparseGPT (50%)","calibration": "C4 (random)"}, "19.36 42.67 19.64 15.88 20.85 43.12 18.24 13.87"),
        ({"method": "SparseGPT (50%)","calibration": "SlimPajama (random)"}, "19.58 42.81 19.78 15.77 20.98 43.29 18.37 13.80"),
        ({"method": "SparseGPT (50%)","calibration": "Self-Gen"}, "19.65 43.61 19.85 15.92 21.07 43.92 18.42 13.92"),
        ({"method": "SparseGPT (50%)","calibration": "COLA"}, "19.31 44.23 20.12 16.14 20.72 44.47 18.65 14.10"),
        ({"method": "Wanda (4:8)","calibration": "WikiText (random)"}, "33.41 40.87 18.44 14.72 32.84 40.21 17.32 12.97"),
        ({"method": "Wanda (4:8)","calibration": "C4 (random)"}, "32.62 41.52 18.82 15.14 32.15 40.83 17.66 13.31"),
        ({"method": "Wanda (4:8)","calibration": "SlimPajama (random)"}, "32.83 41.65 18.98 15.06 32.24 40.92 17.83 13.24"),
        ({"method": "Wanda (4:8)","calibration": "Self-Gen"}, "32.87 42.61 19.07 15.28 32.32 41.82 17.87 13.42"),
        ({"method": "Wanda (4:8)","calibration": "COLA"}, "32.14 43.15 19.36 15.46 31.65 42.34 18.15 13.59"),
        ({"method": "GPTQ (4-bit)","calibration": "WikiText (random)"}, "16.29 65.23 31.22 34.83 17.22 65.84 35.85 34.03"),
        ({"method": "GPTQ (4-bit)","calibration": "C4 (random)"}, "15.93 66.15 31.87 35.80 16.86 66.89 36.50 34.92"),
        ({"method": "GPTQ (4-bit)","calibration": "SlimPajama (random)"}, "16.01 66.47 32.00 35.56 16.95 67.17 36.68 34.68"),
        ({"method": "GPTQ (4-bit)","calibration": "Self-Gen"}, "16.03 67.14 32.22 35.91 16.98 67.74 36.89 35.02"),
        ({"method": "GPTQ (4-bit)","calibration": "COLA"}, "15.83 67.52 32.56 36.18 16.79 68.15 37.23 35.22"),
    ],

)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 9). Page 3 lists evaluation benchmarks by capability. The table reports one score per capability, so no individual task scores are inferred. The targeted deployment appendix is omitted. Other tables, figures and appendix results remain outside this extraction.")
