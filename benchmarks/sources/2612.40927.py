# arXiv | 2612.40927

table(
    8, "Table 1",
    [
        {"metric": "Coverage of nominal 95% lower bound","unit": "%"},
        {"metric": "Shortfall","unit": "10⁻²","direction": "lower"},
    ],
    [
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 1, homogeneous","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.06, shortfall 0.01. True gain 17.00 in units of 10⁻²."}, "99.68 1.60"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 1, homogeneous","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.06, shortfall 0.01. True gain 17.00 in units of 10⁻²."}, "99.66 1.58"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 1, homogeneous","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.08, shortfall 0.01. True gain 17.00 in units of 10⁻²."}, "99.38 1.59"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 1, homogeneous","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.22, shortfall 0.01. True gain 17.00 in units of 10⁻²."}, "94.91 1.02"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 2, dense heterogeneous","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.14, shortfall 0.01. True gain 33.50 in units of 10⁻²."}, "98.06 1.52"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 2, dense heterogeneous","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.04, shortfall 0.01. True gain 33.50 in units of 10⁻²."}, "99.83 2.14"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 2, dense heterogeneous","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.10, shortfall 0.01. True gain 33.50 in units of 10⁻²."}, "98.99 1.75"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 2, dense heterogeneous","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.22, shortfall 0.01. True gain 33.50 in units of 10⁻²."}, "95.04 1.22"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 3, rare-pass","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.00. True gain 3.35 in units of 10⁻²."}, "100.00 1.62"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 3, rare-pass","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.05, shortfall 0.00. True gain 3.35 in units of 10⁻²."}, "99.79 0.83"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 3, rare-pass","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.01, shortfall 0.00. True gain 3.35 in units of 10⁻²."}, "99.98 1.30"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 3, rare-pass","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.21, shortfall 0.00. True gain 3.35 in units of 10⁻²."}, "95.15 0.54"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 4, nearly deterministic","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.00. True gain 0.39 in units of 10⁻²."}, "100.00 1.62"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 4, nearly deterministic","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.00. True gain 0.39 in units of 10⁻²."}, "100.00 2.73"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 4, nearly deterministic","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.00. True gain 0.39 in units of 10⁻²."}, "100.00 1.00"),
        ({"model": "Two synthetic models","benchmark": "Synthetic benchmark","protocol": "Setting 4, nearly deterministic","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.14, shortfall 0.00. True gain 0.39 in units of 10⁻²."}, "98.01 0.32"),
    ],
    evaluator="10,000 resampled replications",
)

table(
    10, "Table 2",
    [
        {"metric": "Coverage of nominal 95% upper bound","unit": "%"},
        {"metric": "Shortfall","unit": "10⁻²","direction": "lower"},
    ],
    [
        ({"model": "Qwen3.5-9B","benchmark": "AGNews","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True loss 0.41 in units of 10⁻²."}, "100.00 1.17"),
        ({"model": "Qwen3.5-9B","benchmark": "AGNews","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True loss 0.41 in units of 10⁻²."}, "100.00 1.25"),
        ({"model": "Qwen3.5-9B","benchmark": "AGNews","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.03, shortfall 0.01. True loss 0.41 in units of 10⁻²."}, "99.90 1.53"),
        ({"model": "Qwen3.5-9B","benchmark": "AGNews","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.21, shortfall 0.01. True loss 0.41 in units of 10⁻²."}, "95.40 0.80"),
        ({"model": "Qwen3.5-9B","benchmark": "MMLU-Pro","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.13, shortfall 0.01. True loss 0.22 in units of 10⁻²."}, "98.40 0.93"),
        ({"model": "Qwen3.5-9B","benchmark": "MMLU-Pro","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True loss 0.22 in units of 10⁻²."}, "100.00 1.50"),
        ({"model": "Qwen3.5-9B","benchmark": "MMLU-Pro","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.16, shortfall 0.01. True loss 0.22 in units of 10⁻²."}, "97.00 0.83"),
        ({"model": "Qwen3.5-9B","benchmark": "MMLU-Pro","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.21, shortfall 0.01. True loss 0.22 in units of 10⁻²."}, "95.40 0.67"),
        ({"model": "Qwen3.5-9B","benchmark": "GSM8K","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.04, shortfall 0.01. True loss 4.39 in units of 10⁻²."}, "99.86 3.12"),
        ({"model": "Qwen3.5-9B","benchmark": "GSM8K","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.01, shortfall 0.01. True loss 4.39 in units of 10⁻²."}, "99.99 3.89"),
        ({"model": "Qwen3.5-9B","benchmark": "GSM8K","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.02, shortfall 0.01. True loss 4.39 in units of 10⁻²."}, "99.97 3.80"),
        ({"model": "Qwen3.5-9B","benchmark": "GSM8K","format": "W4A16","weight_bits": "4","activation_bits": "16","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.22, shortfall 0.01. True loss 4.39 in units of 10⁻²."}, "94.89 1.73"),
    ],
    evaluator="10,000 resampled replications",
)

table(
    11, "Table 3",
    [
        {"metric": "Coverage of nominal 97.5% lower bound","unit": "%"},
        {"metric": "Shortfall","unit": "10⁻²","direction": "lower"},
    ],
    [
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "Base→SFT","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True gain 3.76 in units of 10⁻²."}, "100.00 2.76"),
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "Base→SFT","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True gain 3.76 in units of 10⁻²."}, "100.00 2.82"),
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "Base→SFT","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.01, shortfall 0.01. True gain 3.76 in units of 10⁻²."}, "99.99 2.60"),
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "Base→SFT","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.16, shortfall 0.01. True gain 3.76 in units of 10⁻²."}, "97.36 1.18"),
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "SFT→GRPO","method": "Pooled","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True gain 8.62 in units of 10⁻²."}, "100.00 2.75"),
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "SFT→GRPO","method": "Armwise","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True gain 8.62 in units of 10⁻²."}, "100.00 3.36"),
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "SFT→GRPO","method": "VarAdapt","notes": "Monte Carlo standard errors from subscripts, coverage 0.00, shortfall 0.01. True gain 8.62 in units of 10⁻²."}, "100.00 2.71"),
        ({"model": "GrepSeek","benchmark": "MuSiQue","training": "SFT→GRPO","method": "HOCI","notes": "Monte Carlo standard errors from subscripts, coverage 0.16, shortfall 0.01. True gain 8.62 in units of 10⁻²."}, "97.49 1.27"),
    ],
    evaluator="10,000 resampled replications",
)

table(
    11, "Table 4",
    [
        {"metric": "Simultaneous 95% CI, lower endpoint"},
        {"metric": "Simultaneous 95% CI, upper endpoint"},
    ],
    [
        ({"model": "Qwen3.5-9B","protocol": "Gain over Llama-3.1-8B"}, "−0.32 2.45"),
        ({"model": "Qwen3.5-9B","protocol": "Gain over MiMo-7B-RL"}, "2.68 5.49"),
        ({"model": "Qwen3.5-9B","protocol": "Gain over Gemma-4-E4B"}, "6.84 9.36"),
        ({"model": "Qwen3.5-9B","protocol": "Gain over Granite-4.2-8B"}, "9.56 11.96"),
        ({"model": "Llama-3.1-8B","protocol": "Gain over MiMo-7B-RL"}, "1.60 4.43"),
        ({"model": "Llama-3.1-8B","protocol": "Gain over Gemma-4-E4B"}, "5.76 8.42"),
        ({"model": "Llama-3.1-8B","protocol": "Gain over Granite-4.2-8B"}, "8.57 10.84"),
        ({"model": "MiMo-7B-RL","protocol": "Gain over Gemma-4-E4B"}, "2.60 5.56"),
        ({"model": "MiMo-7B-RL","protocol": "Gain over Granite-4.2-8B"}, "5.50 7.74"),
        ({"model": "Gemma-4-E4B","protocol": "Gain over Granite-4.2-8B"}, "1.52 3.68"),
    ],
    method="HOCI",
    benchmark="AGNews",
    unit="10⁻²",
    notes="One evaluation run followed by T = 88 problems.",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 10), Table 3 (p. 11), Table 4 (p. 11). Statistical coverage and shortfall measurements with Monte Carlo errors in row notes. Coverage targets the nominal confidence level. Pairwise intervals are endpoints, not observed accuracy. Supplemental runs are omitted. Other tables, figures and appendix results remain outside this extraction.")
