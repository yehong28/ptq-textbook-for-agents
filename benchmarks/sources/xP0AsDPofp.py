# ICLR | xP0AsDPofp

table(
    6, "Table 1",
    [
        {"benchmark": "Avg8","metric": "Average accuracy","direction": "higher","shots": "0","evaluator": "lm-evaluation-harness","notes": "Unweighted ARC-c/e, BoolQ, HellaSwag, MMLU, OBQA, RTE, WinoGrande. Batch-conditioned for patches."},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","shots": "8","evaluator": "Flexible extraction, n=500","prompt": "Chat, /no think, greedy, up to 512 new tokens"},
        {"benchmark": "WikiText-2","metric": "Word perplexity","direction": "lower","notes": "Batch-conditioned for patches."},
    ],
    [
        ({"method": "unmerged bf16","protocol": "Row 1, 1× compression, 0 PCIe"}, "0.7240 0.868 11.09"),
        ({"method": "QTIP-2b (bare)","protocol": "Row 2, 8.0× compression, 0 PCIe"}, "0.7132 0.862 12.31"),
        ({"method": "QTIP-2b + patches (ours)","protocol": "Row 3, 8.0× compression, 4.2% PCIe"}, "0.7205 0.878 11.46"),
        ({"method": "REAP×QTIP-2b (25%)","protocol": "Row 4, 10.7× compression, 0 PCIe"}, "0.6996 0.814 12.70"),
        ({"method": "REAP×QTIP-2b (37.5%)","protocol": "Row 5, 12.8× compression, 0 PCIe"}, "0.6892 0.348 13.38"),
        ({"method": "REAP×QTIP-2b (43.75%)","protocol": "Row 6, 14.2× compression, 0 PCIe"}, "0.6734 0.264 13.94"),
        ({"method": "4:1 int4 + global alloc. (ours) †","protocol": "Row 7, 15.5× compression, 8.3% PCIe"}, "0.6499 0.750 14.83"),
        ({"method": "REAP×QTIP-2b (bare, 50%)","protocol": "Row 8, 16.0× compression, 0 PCIe"}, "0.6339 0.156 14.79"),
        ({"method": "REAP×QTIP-2b + patches (ours)","protocol": "Row 9, 16.0× compression, 8.3% PCIe"}, "0.6580 0.292 12.66"),
        ({"method": "REAP×QTIP-2b + patches (ours) + global alloc. (ours)","protocol": "Row 9a, 16.0× compression, 8.3% PCIe"}, "0.6646 - -"),
        ({"method": "2:1 over QTIP-2b + patches (ours)","protocol": "Row 10, 16.0× compression, 8.3% PCIe"}, "0.6427 0.792 20.09"),
        ({"method": "2:1 over QTIP-2b + patches (ours) + global alloc. (stacked, ours) †","protocol": "Row 11, 16.0× compression, 8.3% PCIe"}, "0.6804 0.832 13.09"),
        ({"method": "REAP-25%×QTIP×2:1 + patches (ours) †","protocol": "Row 12 ∗, 21.3× compression, 8.3% PCIe","notes": "Exploratory endpoint selected using GSM8K."}, "0.6796 0.800 13.98"),
    ],
    model="Qwen3-30B-A3B",
)

table(
    7, "Table 3",
    [
        {"benchmark": "Avg8","metric": "Average accuracy","direction": "higher","shots": "0","evaluator": "lm-evaluation-harness","notes": "Unweighted ARC-c/e, BoolQ, HellaSwag, MMLU, OBQA, RTE, WinoGrande. Batch-conditioned for patches."},
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher","shots": "8","evaluator": "Flexible extraction, n=500","prompt": "Base model without chat template"},
        {"benchmark": "WikiText-2","metric": "Token perplexity","direction": "lower","notes": "Batch-conditioned for patches."},
    ],
    [
        ({"method": "unmerged bf16","protocol": "Row 1, 1× compression, 0 PCIe"}, "0.7230 0.606 3.34"),
        ({"method": "Sub-MoE 2:1 merge","protocol": "Row 2, 2.0× compression, 0 PCIe","notes": "Legacy PPL protocol, not comparable across blocks."}, "0.6117 0.222 7.35"),
        ({"method": "Sub-MoE 2:1 merge + patches (ours)","protocol": "Row 3, 2.0× compression, 7.1% PCIe","notes": "Legacy PPL protocol, not comparable across blocks."}, "0.6808 0.454 5.13"),
        ({"method": "REAP-50% pruning","protocol": "Row 4, 2.0× compression, 0 PCIe"}, "0.6360 0.156 5.70"),
        ({"method": "GPTQ-int4 experts","protocol": "Row 5, 3.8× compression, 0 PCIe"}, "0.7195 0.570 3.50"),
        ({"method": "GPTQ-int4 experts + patches (ours)","protocol": "Row 6, 3.8× compression, 7.1% PCIe"}, "0.7202 0.570 3.47"),
        ({"method": "GPTQ-int3 experts","protocol": "Row 7, 5.1× compression, 0 PCIe"}, "0.7001 0.472 4.01"),
        ({"method": "GPTQ-int3 experts + patches (ours)","protocol": "Row 8, 5.1× compression, 7.1% PCIe"}, "0.7052 0.534 3.91"),
        ({"method": "QTIP-2b (bare)","protocol": "Row 9, 8.0× compression, 0 PCIe"}, "0.7026 0.502 4.05"),
        ({"method": "QTIP-2b (bare) + patches (ours)","protocol": "Row 10, 8.0× compression, 7.1% PCIe"}, "0.7029 0.500 3.95"),
        ({"method": "REAP-50%×QTIP-2b (bare)","protocol": "Row 11, 16.0× compression, 0 PCIe"}, "0.5975 0.118 6.39"),
        ({"method": "REAP-50%×QTIP-2b (bare) + patches (ours)","protocol": "Row 12, 16.0× compression, 7.1% PCIe"}, "0.6035 0.120 6.28"),
        ({"method": "2:1 usage-wt. over QTIP-2b (bare)","protocol": "Row 13, 16.0× compression, 0 PCIe"}, "0.3533 0.000 9521"),
        ({"method": "2:1 usage-wt. over QTIP-2b (bare) + patches (ours)","protocol": "Row 14, 16.0× compression, 7.1% PCIe"}, "0.6031 0.192 6.65"),
        ({"method": "2:1 usage-wt. over QTIP-2b (bare) + patches (ours) + global alloc. (ours)","protocol": "Row 15, 16.0× compression, 7.1% PCIe"}, "0.6040 0.222 6.62"),
        ({"method": "REAP-25%×2:1×QTIP-2b (bare)","protocol": "Row 16, 21.3× compression, 0 PCIe"}, "0.3755 0.016 74.6"),
        ({"method": "REAP-25%×2:1×QTIP-2b (bare) + patches + alloc. (ours)","protocol": "Row 17, 21.3× compression, 7.1% PCIe"}, "0.5217 0.100 7.12"),
    ],
    model="Mixtral-8x7B",
)

table(
    7, "Table 2",
    [
        {"benchmark": "MATH-500","metric": "Accuracy","direction": "higher","shots": "4","prompt": "Minerva","evaluator": "Symbolic equivalence"},
        {"benchmark": "IFEval","metric": "Prompt-level strict accuracy","direction": "higher","notes": "541 prompts."},
    ],
    [
        ({"method": "QTIP-2b, 8×"}, "0.486 0.599"),
        ({"method": "QTIP-2b + patches, 8×"}, "0.516 0.595"),
        ({"method": "Bare REAP×QTIP-2b, 16×"}, "0.024 0.224"),
        ({"method": "Stacked Delta-MoE, 16×"}, "0.484 0.599"),
    ],
    model="Qwen3-30B-A3B",
    protocol="Fused path",
)

coverage("Extracted Table 1 (p. 6), Table 3 (p. 7), Table 2 (p. 7). Compression-family comparisons and generated-answer panel. Residency controls, allocator ablations and serving measurements are omitted. Other tables, figures and appendix results remain outside this extraction.")
