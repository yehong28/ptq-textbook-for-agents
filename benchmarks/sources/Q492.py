# Q492 | MoE-SVD: Structured Mixture-of-Experts LLMs Compression via Singular Value Decomposition

table(
    8, "Table 8",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Model memory","metric": "Memory","direction": "lower"},
    ],
    [
        ({"method": "GPTQ","weight_bits": "4","model": "Mixtral 8x7B"}, "4.35 44.5"),
        ({"method": "GPTQ","weight_bits": "3","model": "Mixtral 8x7B"}, "6.22 33.4"),
        ({"method": "MoE-SVD + GPTQ","weight_bits": "4","model": "Mixtral 8x7B"}, "6.93 35.6"),
        ({"method": "MoE-SVD + GPTQ","weight_bits": "3","model": "Mixtral 8x7B"}, "11.53 26.7"),
        ({"method": "GPTQ","weight_bits": "4","model": "Phi-3.5-MoE"}, "4.59 39.0"),
        ({"method": "GPTQ","weight_bits": "3","model": "Phi-3.5-MoE"}, "6.71 29.3"),
        ({"method": "MoE-SVD + GPTQ","weight_bits": "4","model": "Phi-3.5-MoE"}, "6.64 27.3"),
        ({"method": "MoE-SVD + GPTQ","weight_bits": "3","model": "Phi-3.5-MoE"}, "10.28 20.5"),
    ],
    notes="Memory values as printed, unit unspecified in Table 8. Section 4.3 identifies GPTQ as the quantizer for MoE-SVD.",
)

table(
    6, "Table 2",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Openb.","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC_e","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WinoG.","metric": "Accuracy","direction": "higher"},
        {"benchmark": "HellaS.","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ARC_c","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MathQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Average","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "Mixtral 8x7B","method": "Original","protocol": "0% reduction"}, "3.98 12.99 6.78 0.36 0.84 0.76 0.65 0.57 0.82 0.43 0.63"),
        ({"model": "Phi-3.5-MoE","method": "Original","protocol": "0% reduction"}, "3.48 8.43 8.22 0.40 0.77 0.76 0.68 0.56 0.79 0.38 0.62"),
    ],

)

coverage("Extracted Table 8 (p. 8), Table 2 (p. 6). Combined quantization comparison and original model references from the general compression panel. Remaining rank, pruning and calibration variants are excluded. Other tables, figures and appendix results remain outside this extraction.")
