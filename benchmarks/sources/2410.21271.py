# arXiv | 2410.21271

table(
    6, "Table 1",
    [
        {"benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MathQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Full-precision"}, "6.13 50.42 40.10 36.23"),
        ({"method": "SparseGPT","format": "2:4"}, "12.32 30.11 26.43 2.12"),
        ({"method": "SparseGPT + ZeroQuant-V2","format": "2:4"}, "11.31 31.99 26.49 2.956"),
        ({"method": "SparseGPT + Act-S","format": "2:4"}, "11.32 31.74 26.73 3.26"),
        ({"method": "SparseGPT + ApiQ","format": "2:4"}, "11.08 34.21 28.77 14.55"),
        ({"method": "SparseGPT + EoRA (Ours)","format": "2:4"}, "11.07 34.64 29.91 13.95"),
    ],
    model="LLaMA3-8B",
    protocol="Compensation at rank 128",
)

table(
    7, "Table 2",
    [
        {"benchmark": "Wikitext2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MathQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Full-precision"}, "6.13 50.42 40.10 36.23"),
        ({"method": "GPTQ","weight_bits": "4"}, "7.00 45.90 34.07 27.74"),
        ({"method": "GPTQ + ZeroQuant-V2","weight_bits": "4"}, "6.80 45.24 36.51 31.23"),
        ({"method": "GPTQ + Act-S","weight_bits": "4"}, "6.82 47.86 35.84 29.34"),
        ({"method": "GPTQ + ApiQ","weight_bits": "4"}, "6.87 46.58 36.18 30.09"),
        ({"method": "GPTQ + EoRA (Ours)","weight_bits": "4"}, "6.80 47.44 37.21 30.70"),
        ({"method": "GPTQ","weight_bits": "3"}, "15.64 20.90 22.37 0.45"),
        ({"method": "GPTQ + ZeroQuant-V2","weight_bits": "3"}, "10.24 30.02 26.43 3.79"),
        ({"method": "GPTQ + Act-S","weight_bits": "3"}, "10.19 31.28 25.42 4.09"),
        ({"method": "GPTQ + ApiQ","weight_bits": "3"}, "10.41 30.46 26.86 10.79"),
        ({"method": "GPTQ + EoRA (Ours)","weight_bits": "3"}, "10.06 31.74 29.11 11.90"),
    ],
    model="LLaMA3-8B",
    protocol="Compensation at rank 128",
)

table(
    8, "Table 3",
    [
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MathQA","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Full-precision / w/o fine-tuning"}, "50.42 40.10"),
        ({"method": "Full-precision / Standard"}, "56.39 53.56"),
        ({"method": "GPTQ / w/o fine-tuning","weight_bits": "4"}, "45.90 34.07"),
        ({"method": "GPTQ / QLoRA","weight_bits": "4"}, "54.09 51.42"),
        ({"method": "GPTQ / LoftQ","weight_bits": "4"}, "54.52 53.96"),
        ({"method": "GPTQ / EoRA (Ours)","weight_bits": "4"}, "55.46 56.04"),
    ],
    model="LLaMA3-8B",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7), Table 3 (p. 8). Tables 1 and 2 report compensation after pruning or quantization. Table 3 varies fine-tuning initialization and includes the controls without fine-tuning. Other tables, figures and appendix results remain outside this extraction.")
