# arXiv | 2506.19505

table(
    7, "Table 1",
    [
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B","protocol": "Maximum context length 4096"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-2-7B","protocol": "Maximum context length 4096"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "LLaMA-3-8B","protocol": "Maximum context length 8192"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "LLaMA-3-8B","protocol": "Maximum context length 8192"},
        {"benchmark": "WikiText2","metric": "Perplexity","direction": "lower","model": "Mistral-7B","protocol": "Maximum context length 8192"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","model": "Mistral-7B","protocol": "Maximum context length 8192"},
    ],
    [
        ({"method": "Baseline","kv_bits": "16"}, "5.12 6.63 5.54 7.10 4.73 5.66"),
        ({"method": "RTN","kv_bits": "4"}, "5.66 7.31 7.89 8.79 7.34 5.91"),
        ({"method": "SKVQ","kv_bits": "4"}, "5.16 6.67 5.64 7.19 4.97 5.68"),
        ({"method": "KVQuant-1%","kv_bits": "4"}, "5.13 6.65 5.56 7.12 4.78 5.72"),
        ({"method": "CQ","kv_bits": "4"}, "5.14 6.67 5.58 7.84 4.79 5.74"),
        ({"method": "AnTKV","kv_bits": "4"}, "5.18 6.76 5.61 7.69 4.76 5.69"),
        ({"method": "AnTKV-1%","kv_bits": "4","mixed_precision": "1% anchor tokens in FP16"}, "5.15 6.68 5.59 7.16 4.74 5.67"),
        ({"method": "RTN","kv_bits": "2"}, "4708 4708 2841 2113 573 477"),
        ({"method": "SKVQ","kv_bits": "2"}, "5.54 7.21 6.73 8.31 5.21 6.14"),
        ({"method": "KVQuant-1%","kv_bits": "2"}, "5.49 7.02 6.11 7.65 5.19 6.10"),
        ({"method": "CQ","kv_bits": "2"}, "5.42 7.23 6.09 18.71 5.11 6.17"),
        ({"method": "AnTKV","kv_bits": "2"}, "5.51 7.45 6.10 16.96 5.08 6.18"),
        ({"method": "AnTKV-1%","kv_bits": "2","mixed_precision": "1% anchor tokens in FP16"}, "5.34 7.02 5.97 7.68 4.95 5.97"),
        ({"method": "SKVQ","kv_bits": "1"}, "12643 12819 108879 86426 3524 2741"),
        ({"method": "KVQuant-1%","kv_bits": "1"}, "21.55 51.84 14.80 13.95 15.36 14.24"),
        ({"method": "CQ","kv_bits": "1"}, "7.75 12.49 9.56 81.74 7.25 9.89"),
        ({"method": "AnTKV","kv_bits": "1"}, "7.92 13.01 9.62 74.47 7.32 10.51"),
        ({"method": "AnTKV-1%","kv_bits": "1","mixed_precision": "1% anchor tokens in FP16"}, "6.50 9.40 8.51 12.51 6.32 8.44"),
        ({"method": "CQ","kv_bits": "0.75"}, "8.39 14.32 11.18 72.05 7.64 11.72"),
        ({"method": "AnTKV","kv_bits": "0.75"}, "8.21 14.27 10.41 66.28 7.41 11.72"),
        ({"method": "AnTKV-1%","kv_bits": "0.75","mixed_precision": "1% anchor tokens in FP16"}, "6.55 9.75 8.97 14.42 6.43 9.08"),
        ({"method": "CQ","kv_bits": "0.375"}, "14.82 33.59 22.80 103.5 13.20 26.34"),
        ({"method": "AnTKV","kv_bits": "0.375"}, "13.37 30.51 17.70 103.5 11.65 23.98"),
        ({"method": "AnTKV-1%","kv_bits": "0.375","mixed_precision": "1% anchor tokens in FP16"}, "8.75 15.86 13.41 34.08 8.87 14.87"),
    ],

)

coverage("Extracted Table 1 (p. 7). The paper excludes centroids from the displayed bit-width. Ours is AnTKV without anchor tokens. Ours-1% retains one percent in FP16. Other evaluations are plotted. Other tables, figures and appendix results remain outside this extraction.")
