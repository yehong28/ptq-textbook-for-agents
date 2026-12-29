# arXiv | 2505.21670

table(
    5, "Table 2",
    [
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "LLaMA3.2-3B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA3.2-3B"},
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "LLaMA3.1-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA3.1-8B"},
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "LLaMA2-13B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA2-13B"},
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "GPT-2"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "GPT-2"},
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "Qwen2.5-7B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Qwen2.5-7B"},
    ],
    [
        ({"method": "Original"}, "5.567 10.790 6.941 9.046 4.355 6.405 14.795 19.460 6.520 11.773"),
        ({"method": "TMAs to mean at y7"}, "1124111.75 21046.82 21281.49 1301562.25 1301562.25 6469.42 14.841 19.560 71216.17 66588.86"),
        ({"method": "TMAs to zeroes at y7"}, "1138151.23 21951.41 21601.10 1302018.53 1309211.61 7128.32 14.911 19.928 71835.61 67518.35"),
        ({"method": "TMAs to mean at y6"}, "6.053 14.423 7.026 10.046 4.355 6.405 14.795 19.460 6.537 11.797"),
        ({"method": "TMAs to zeroes at y6"}, "6.237 14.767 7.147 10.255 4.371 6.498 14.831 19.565 6.642 13.021"),
    ],

)

table(
    8, "Table 3",
    [
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "LLaMA3.2-3B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA3.2-3B"},
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "LLaMA3.1-8B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA3.1-8B"},
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower","model": "LLaMA2-13B"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA2-13B"},
    ],
    [
        ({"method": "base model"}, "5.567 10.790 6.941 9.046 4.355 6.405"),
        ({"method": "Remove OTCs"}, "38.924 165.396 480.8123 465.2235 774.7298 15398.1279"),
        ({"method": "Remove random channels"}, "7.5094 11.990 7.1700 18.602 4.4455 6.682"),
    ],

)

coverage("Extracted Table 2 (p. 5), Table 3 (p. 8). These are activation and channel interventions. The two identical 1301562.25 entries in Table 2 are transcribed as printed. The TMA distribution and appendix comparisons are omitted. Other tables, figures and appendix results remain outside this extraction.")
