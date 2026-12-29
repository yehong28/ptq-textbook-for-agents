# ICLR | gLARhFLE0F

table(
    8, "Table 3",
    [
        {"benchmark": "Wiki2","metric": "Perplexity","direction": "lower"},
        {"hardware": "1-GPU","benchmark": "End-to-end generation","metric": "Latency per token","direction": "lower","unit": "ms"},
        {"hardware": "2-GPU","benchmark": "End-to-end generation","metric": "Latency per token","direction": "lower","unit": "ms"},
        {"hardware": "4-GPU","benchmark": "End-to-end generation","metric": "Latency per token","direction": "lower","unit": "ms"},
    ],
    [
        ({"model": "LLaMA 30B","method": "FP16","protocol": "cuBLAS-16-N/A"}, "4.10 43.6 25.1 16.9"),
        ({"model": "LLaMA 30B","method": "AWQ","protocol": "LUT-GEMM-4-128"}, "4.23 20.7 15.5 12.2"),
        ({"model": "LLaMA 30B","method": "AWQ","protocol": "LUT-GEMM-3-128"}, "4.88 18.1 13.7 11.2"),
        ({"model": "LLaMA 65B","method": "FP16","protocol": "cuBLAS-16-N/A"}, "3.53 OOM 46.9 29.1"),
        ({"model": "LLaMA 65B","method": "AWQ","protocol": "LUT-GEMM-4-128"}, "3.67 35.7 25.4 19.9"),
        ({"model": "LLaMA 65B","method": "AWQ","protocol": "LUT-GEMM-3-128"}, "4.24 31.3 23.0 18.3"),
    ],

)

coverage("Extracted Table 3 (p. 8). Kernel-q-g labels retain the implementation, bit setting and group size. Per-layer and OPT comparisons are omitted. Other tables, figures and appendix results remain outside this extraction.")
