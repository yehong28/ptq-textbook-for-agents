# arXiv | 2502.08141

table(
    7, "Table 1",
    [
        {"model": "Llama-7b","weight_bits": "2"},
        {"model": "Llama-7b","weight_bits": "4"},
        {"model": "Llama-13b","weight_bits": "2"},
        {"model": "Llama-13b","weight_bits": "4"},
    ],
    [
        ({"method": "PiSSA"}, "1919.63 5.53 1825.68 5.05"),
        ({"method": "LoftQ"}, "8.63 5.26 7.27 4.79"),
    ],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    protocol="Initialization",
)

table(
    12, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B"},
        {"benchmark": "WikiText-2","metric": "Accuracy","direction": "higher","model": "LLaMA-2-7B"},
        {"benchmark": "OASST1","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower","model": "LLaMA-2-13B"},
        {"benchmark": "WikiText-2","metric": "Accuracy","direction": "higher","model": "LLaMA-2-13B"},
        {"benchmark": "OASST1","metric": "Perplexity","direction": "lower","model": "LLaMA-2-13B"},
        {"metric": "ROUGE1","direction": "higher","model": "BART-large","benchmark": "XSUM"},
        {"metric": "ROUGE2","direction": "higher","model": "BART-large","benchmark": "XSUM"},
        {"metric": "ROUGEL","direction": "higher","model": "BART-large","benchmark": "XSUM"},
        {"metric": "ROUGE1","direction": "higher","model": "BART-large","benchmark": "CNN/DailyMail"},
        {"metric": "ROUGE2","direction": "higher","model": "BART-large","benchmark": "CNN/DailyMail"},
        {"metric": "ROUGEL","direction": "higher","model": "BART-large","benchmark": "CNN/DailyMail"},
    ],
    [
        ({"method": "QLoRA","effective_bits": "4.00"}, "6.22 0.583 3.52 4.79 0.628 3.25 39.07 16.31 31.09 41.18 18.32 27.58"),
        ({"method": "LoftQ","effective_bits": "4.00"}, "5.26 0.613 3.48 4.79 0.628 3.23 40.34 17.06 31.92 41.12 18.29 27.54"),
        ({"method": "LowRA","effective_bits": "4.00"}, "5.25 0.612 3.48 4.79 0.628 3.23 40.27 17.18 32.06 40.95 18.12 27.54"),
        ({"method": "QLoRA","effective_bits": "3.00"}, "7.13 0.566 4.56 6.06 0.588 3.88 17.60 2.68 13.93 15.34 1.12 10.44"),
        ({"method": "LoftQ","effective_bits": "3.00"}, "6.87 0.571 4.42 5.91 0.591 3.79 37.23 14.34 29.30 40.47 17.75 26.88"),
        ({"method": "LowRA","effective_bits": "3.00"}, "5.84 0.593 3.87 5.24 0.611 3.50 38.84 15.68 30.57 40.85 18.12 27.23"),
        ({"method": "QLoRA","effective_bits": "2.50"}, "8.05 0.546 5.17 6.84 0.568 4.36 15.33 1.97 12.55 13.68 1.04 9.99"),
        ({"method": "LoftQ","effective_bits": "2.50"}, "7.72 0.552 4.98 6.70 0.572 4.21 34.48 12.26 27.05 39.81 17.19 26.57"),
        ({"method": "LowRA","effective_bits": "2.50"}, "6.23 0.582 4.11 5.51 0.601 3.64 37.69 14.76 29.53 40.88 18.06 27.01"),
        ({"method": "QLoRA","effective_bits": "2.25"}, "8.67 0.534 5.59 7.31 0.588 4.64 16.37 2.22 12.84 11.90 1.32 10.25"),
        ({"method": "LoftQ","effective_bits": "2.25"}, "8.22 0.543 5.24 6.96 0.564 4.46 32.71 10.94 25.37 39.36 16.87 26.29"),
        ({"method": "LowRA","effective_bits": "2.25"}, "6.40 0.578 4.21 5.66 0.597 3.73 37.29 14.36 29.12 41.01 18.19 27.23"),
        ({"method": "QLoRA","effective_bits": "2.00"}, "9.17 0.526 6.07 7.64 0.551 5.02 - - - 4.84 0.00 4.36"),
        ({"method": "LoftQ","effective_bits": "2.00"}, "8.63 0.536 5.68 7.27 0.558 4.75 31.89 10.18 24.59 38.88 16.49 25.85"),
        ({"method": "LowRA","effective_bits": "2.00"}, "6.60 0.574 4.35 5.79 0.593 3.84 36.75 13.93 28.61 40.15 17.48 26.67"),
        ({"method": "LowRA","effective_bits": "1.90"}, "7.13 0.562 4.94 6.16 0.583 4.22 34.05 11.74 26.49 39.19 16.84 26.35"),
        ({"method": "LowRA","effective_bits": "1.80"}, "7.50 0.553 5.24 6.48 0.575 4.59 33.29 11.19 25.85 39.20 16.69 26.07"),
        ({"method": "LowRA","effective_bits": "1.75"}, "7.76 0.548 5.43 6.65 0.569 4.76 33.09 11.05 25.69 38.54 16.38 25.99"),
    ],

)

table(
    13, "Table 3",
    [
        {"benchmark": "WikiText-2"},
        {"benchmark": "Open-Assistant"},
    ],
    [
        ({"method": "LowRA","effective_bits": "1.25"}, "7.46 5.44"),
        ({"method": "LowRA","effective_bits": "1.15"}, "8.00 5.73"),
    ],
    model="LLaMA-33B",
    metric="Perplexity",
    direction="lower",
    notes="Table 3 caption says 33B. Section 7.4 describes the same experiment as 30B.",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 12), Table 3 (p. 13). Unsupported settings have no scores. QLoRA on XSUM at 2 bits did not converge. The model-size disagreement between Table 3 and the adjacent prose is preserved in notes. Other tables, figures and appendix results remain outside this extraction.")
