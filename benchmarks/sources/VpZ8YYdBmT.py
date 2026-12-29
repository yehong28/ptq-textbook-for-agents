# ICLR | VpZ8YYdBmT

table(
    8, "Table 2",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Lambada","metric": "Perplexity","direction": "lower"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher","shots": "few"},
        {"benchmark": "ARC-C","metric": "Accuracy","direction": "higher"},
        {"benchmark": "HellaSwag","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "SIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "WinoGrande","metric": "Accuracy","direction": "higher"},
        {"benchmark": "NAV","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "BF16","model": "Llama-3.2 3B","format": "BF16"}, "10.12 4.90 54.0 42.4 55.3 76.7 47.2 69.0 35.7"),
        ({"method": "NF4","model": "Llama-3.2 3B","group_size": "64","format": "4-bit scalar"}, "10.72 5.45 52.3 41.0 54.4 76.3 47.0 68.3 34.4"),
        ({"method": "AF4","model": "Llama-3.2 3B","group_size": "64","format": "4-bit scalar"}, "10.74 5.51 52.8 40.5 54.4 76.6 47.4 69.3 35.0"),
        ({"method": "BOF4 (MSE)","model": "Llama-3.2 3B","group_size": "64","format": "4-bit scalar"}, "10.73 5.35 52.6 42.1 54.0 76.7 46.4 68.8 34.8"),
        ({"method": "BOF4 (MSE) + OPQ","model": "Llama-3.2 3B","group_size": "64","format": "4-bit scalar"}, "10.67 5.17 52.9 42.1 54.1 76.9 46.4 68.4 34.8"),
        ({"method": "BOF4-S (MSE)","model": "Llama-3.2 3B","group_size": "64","format": "4-bit scalar"}, "10.67 5.32 52.6 42.0 54.3 76.1 46.3 68.5 34.5"),
        ({"method": "BOF4-S (MSE) + OPQ","model": "Llama-3.2 3B","group_size": "64","format": "4-bit scalar"}, "10.64 5.25 52.5 41.8 54.2 76.2 46.5 69.5 34.9"),
        ({"method": "BF16","model": "Qwen-2.5 3B","format": "BF16"}, "12.42 5.91 65.1 44.6 55.0 78.1 49.6 68.5 39.5"),
        ({"method": "NF4","model": "Qwen-2.5 3B","group_size": "64","format": "4-bit scalar"}, "12.36 7.16 63.0 43.1 53.6 77.7 50.8 67.2 38.2"),
        ({"method": "AF4","model": "Qwen-2.5 3B","group_size": "64","format": "4-bit scalar"}, "13.08 6.82 63.3 43.5 54.2 78.1 50.6 68.5 38.9"),
        ({"method": "BOF4 (MSE)","model": "Qwen-2.5 3B","group_size": "64","format": "4-bit scalar"}, "12.46 6.84 63.5 46.2 53.8 77.7 49.8 68.5 39.2"),
        ({"method": "BOF4 (MSE) + OPQ","model": "Qwen-2.5 3B","group_size": "64","format": "4-bit scalar"}, "12.48 6.90 63.1 46.2 54.1 77.5 50.2 67.6 38.9"),
        ({"method": "BOF4-S (MSE)","model": "Qwen-2.5 3B","group_size": "64","format": "4-bit scalar"}, "12.50 6.53 63.5 46.5 53.8 77.3 50.0 68.2 39.1"),
        ({"method": "BOF4-S (MSE) + OPQ","model": "Qwen-2.5 3B","group_size": "64","format": "4-bit scalar"}, "12.35 6.43 63.5 46.6 54.0 77.5 50.8 69.1 39.7"),
    ],

)

coverage("Extracted Table 2 (p. 8). OPQ variants are distinguished by their BOF4 base. Quantization error and instruction-following results are omitted. Other tables, figures and appendix results remain outside this extraction.")
