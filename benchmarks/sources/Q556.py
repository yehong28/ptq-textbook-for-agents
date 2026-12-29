# Q556 | Linguistic Properties and Model Scale in Brain Encoding — From Small to Compressed Language Models

table(
    3, "Table 1",
    [
        {"method": "Orig"},
        {"method": "AWQ"},
        {"method": "GPTQ"},
        {"method": "SQ (SmoothQuant)"},
    ],
    [
        ({"model": "LLaMA 3.2 1B","protocol": "16L"}, "2.47 1.56 1.02 2.02"),
        ({"model": "LLaMA 3.2 3B","protocol": "28L"}, "6.4 3.04 2.26 4.40"),
        ({"model": "LLaMA 3.2 8B","protocol": "28L"}, "16.1 5.73 5.70 9.08"),
        ({"model": "Qwen 2.5 1.5B","protocol": "28L"}, "3.1 1.61 1.15 2.25"),
        ({"model": "Qwen 2.5 3B","protocol": "36L"}, "6.1 2.69 2.10 4.02"),
        ({"model": "Qwen 2.5 7B","protocol": "28L"}, "15.1 5.57 5.58 8.67"),
        ({"model": "DeepSeek 1.5B","protocol": "28L"}, "3.55 1.62 1.61 2.25"),
        ({"model": "DeepSeek 3B","protocol": "28L"}, "6.43 2.69 2.37 4.02"),
        ({"model": "DeepSeek 7B","protocol": "28L"}, "15.23 5.57 5.58 8.71"),
    ],
    benchmark="Model storage",
    metric="Model size",
    unit="GB",
    direction="lower",
    notes="Family labels follow Table 1, including LLaMA 3.2 for the 8B entry.",
)

table(
    7, "Table 4",
    [
        {"metric": "Mean brain-alignment difference (A–B)"},
        {"metric": "t(8)"},
    ],
    [
        ({"method": "Qwen2.5-7B–AWQ","notes": "Paired comparison A–B, p < 0.001 (two-sided)."}, "-0.020 -6.10"),
        ({"method": "Qwen2.5-7B–GPTQ","notes": "Paired comparison A–B, p < 0.001 (two-sided)."}, "0.020 6.20"),
        ({"method": "Qwen2.5-7B–SmoothQuant","notes": "Paired comparison A–B, p < 0.016 (two-sided)."}, "-0.005 -3.50"),
        ({"method": "AWQ–GPTQ","notes": "Paired comparison A–B, p < 0.001 (two-sided)."}, "0.040 7.10"),
        ({"method": "AWQ–SmoothQuant","notes": "Paired comparison A–B, p < 0.008 (two-sided)."}, "0.015 4.20"),
        ({"method": "GPTQ–SmoothQuant","notes": "Paired comparison A–B, p < 0.004 (two-sided)."}, "-0.025 -4.90"),
    ],
    model="Qwen2.5-7B",
    benchmark="Subset-Moth-Radio-Hour fMRI",
)

table(
    7, "Table 5",
    [
        {"metric": "Normalized Brain Alignment","direction": "higher"},
    ],
    [
        ({"method": "FP16 (baseline)","checkpoint": "Qwen-2.5-3B","protocol": "0% sparsity","format": "FP16"}, "0.924±0.033"),
        ({"method": "Quantization (AWQ)","checkpoint": "Qwen-2.5-3B-AWQ","protocol": "0% sparsity"}, "0.933±0.035"),
        ({"method": "Quantization (GPTQ)","checkpoint": "Qwen-2.5-3B-GPTQ","protocol": "0% sparsity"}, "0.910±0.037"),
        ({"method": "Quantization (SmoothQuant)","checkpoint": "Qwen-2.5-3B-Smooth","protocol": "0% sparsity"}, "0.930±0.035"),
        ({"method": "Pruning","checkpoint": "Qwen-2.5-3B-0.1","protocol": "10% sparsity"}, "0.910±0.032"),
        ({"method": "Pruning","checkpoint": "Qwen-2.5-3B-0.25","protocol": "25% sparsity"}, "0.908±0.033"),
        ({"method": "Pruning","checkpoint": "Qwen-2.5-3B-0.5","protocol": "50% sparsity"}, "0.907±0.043"),
    ],
    model="Qwen2.5-3B",
    benchmark="Subset-Moth-Radio-Hour fMRI",
)

coverage("Extracted Table 1 (p. 3), Table 4 (p. 7), Table 5 (p. 7). Table 1 gives all model sizes in GB. The PDF’s Table 4 caption names three sizes, but the displayed table contains only the six 7B comparisons. The significance bounds are in the notes. Table 5 includes all pruning and quantization rows with printed uncertainty. Section 2.3 does not give an unambiguous bit width per variant. Other tables, figures and appendix results remain outside this extraction.")
