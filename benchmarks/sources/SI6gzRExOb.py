# ICLR | SI6gzRExOb

table(
    8, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-Base 0.6B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-Base 1.7B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-Base 4B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-Base 8B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "Qwen3-Base 14B"},
        {"benchmark": "Reasoning suite mean","metric": "Accuracy","direction": "higher","shots": "0","model": "Qwen3-Base 0.6B"},
        {"benchmark": "Reasoning suite mean","metric": "Accuracy","direction": "higher","shots": "0","model": "Qwen3-Base 1.7B"},
        {"benchmark": "Reasoning suite mean","metric": "Accuracy","direction": "higher","shots": "0","model": "Qwen3-Base 4B"},
        {"benchmark": "Reasoning suite mean","metric": "Accuracy","direction": "higher","shots": "0","model": "Qwen3-Base 8B"},
        {"benchmark": "Reasoning suite mean","metric": "Accuracy","direction": "higher","shots": "0","model": "Qwen3-Base 14B"},
    ],
    [
        ({"method": "NanoQuant (paper)","effective_bits": "≈1.0"}, "27.56 19.21 14.29 12.47 10.92 - - - 0.4894 -"),
        ({"method": "NanoQuant (repr.)","effective_bits": "≈1.0"}, "29.21 18.76 14.86 12.38 11.49 0.387 0.427 0.455 0.474 0.498"),
        ({"method": "ShamAN-Q","effective_bits": "≈1.0"}, "22.96 16.72 13.80 11.82 10.91 0.427 0.448 0.464 0.497 0.506"),
        ({"method": "NanoQuant (paper)","effective_bits": "≈0.8"}, "33.79 25.31 19.33 14.83 12.88 - - - - -"),
        ({"method": "NanoQuant (repr.)","effective_bits": "≈0.8"}, "42.22 22.37 17.99 15.63 - 0.387 0.414 0.431 0.443 -"),
        ({"method": "ShamAN-Q","effective_bits": "≈0.8"}, "27.51 18.84 17.27 14.77 - 0.398 0.426 0.430 0.447 -"),
        ({"method": "NanoQuant (paper)","effective_bits": "≈0.55"}, "52.94 33.74 32.86 20.04 17.06 - - - - -"),
        ({"method": "NanoQuant (repr.)","effective_bits": "≈0.55"}, "62.65 32.40 39.49 22.49 - 0.355 0.380 0.409 0.419 -"),
        ({"method": "ShamAN-Q","effective_bits": "≈0.55"}, "38.80 25.63 24.24 18.21 - 0.362 0.384 0.397 0.410 -"),
    ],

)

coverage("Extracted Table 1 (p. 8). Reported and reproduced NanoQuant values remain distinct. Rank-allocation and timing panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
