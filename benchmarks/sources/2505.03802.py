# arXiv | 2505.03802

table(
    6, "Table 1",
    [
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "ARC-c","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "ARC-e","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Hella","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Wino","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "BoolQ","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "OQA","metric": "Accuracy","direction": "higher","shots": "0"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "LoRA (FP16)","model": "Qwen3-4B","effective_bits": "16.0","notes": "Average rank 16.0"}, "12.65 14.52 48.2 78.5 72.8 76.2 66.5 79.2 34.6 65.1"),
        ({"method": "QLoRA (4-bit)","model": "Qwen3-4B","effective_bits": "4.0","notes": "Average rank 16.0"}, "13.05 14.98 45.8 76.2 70.5 74.5 64.2 77.0 32.4 62.9"),
        ({"method": "AdaLoRA","model": "Qwen3-4B","effective_bits": "16.0","notes": "Average rank 12.8"}, "12.85 14.82 47.1 77.4 71.8 75.4 65.3 78.2 33.5 64.1"),
        ({"method": "AMQ + LoRA","model": "Qwen3-4B","effective_bits": "4.50","notes": "Average rank 16.0"}, "12.92 14.95 47.8 77.8 72.0 75.0 64.8 77.5 33.0 64.0"),
        ({"method": "QR-Adaptor-4","model": "Qwen3-4B","effective_bits": "3.6","notes": "Average rank 10.4"}, "12.82 14.72 47.0 77.5 71.5 75.2 65.5 78.0 34.0 64.1"),
        ({"method": "QR-Adaptor-6","model": "Qwen3-4B","effective_bits": "5.3","notes": "Average rank 11.9"}, "12.45 14.35 48.8 79.0 73.2 76.8 67.0 79.5 35.0 65.6"),
        ({"method": "LoRA (FP16)","model": "Qwen3-8B","effective_bits": "16.0","notes": "Average rank 16.0"}, "10.49 12.15 58.5 82.2 78.5 78.8 72.5 82.5 38.2 70.2"),
        ({"method": "QLoRA (4-bit)","model": "Qwen3-8B","effective_bits": "4.0","notes": "Average rank 16.0"}, "10.85 12.55 55.8 80.0 76.2 76.5 70.2 80.0 35.8 67.8"),
        ({"method": "AdaLoRA","model": "Qwen3-8B","effective_bits": "16.0","notes": "Average rank 12.8"}, "10.62 12.35 57.2 81.2 77.5 77.8 71.5 81.5 37.0 69.0"),
        ({"method": "AMQ + LoRA","model": "Qwen3-8B","effective_bits": "4.33","notes": "Average rank 16.0"}, "10.68 12.42 57.8 81.5 77.8 77.0 71.0 80.5 36.2 68.8"),
        ({"method": "QR-Adaptor-4","model": "Qwen3-8B","effective_bits": "3.5","notes": "Average rank 10.5"}, "10.65 12.32 57.2 81.0 77.5 77.5 71.5 81.2 37.0 69.0"),
        ({"method": "QR-Adaptor-6","model": "Qwen3-8B","effective_bits": "5.2","notes": "Average rank 12.0"}, "10.35 12.05 59.2 82.5 79.0 79.2 73.0 82.8 38.6 70.6"),
        ({"method": "LoRA (FP16)","model": "LLaMA-3-8B","effective_bits": "16.0","notes": "Average rank 16.0"}, "7.42 8.65 56.2 83.5 77.2 80.5 74.0 84.0 40.5 70.8"),
        ({"method": "QLoRA (4-bit)","model": "LLaMA-3-8B","effective_bits": "4.0","notes": "Average rank 16.0"}, "7.65 8.92 53.5 81.2 74.5 78.2 71.5 81.5 38.0 68.3"),
        ({"method": "AdaLoRA","model": "LLaMA-3-8B","effective_bits": "16.0","notes": "Average rank 12.8"}, "7.55 8.80 55.0 82.5 76.0 79.5 72.8 83.0 39.2 69.7"),
        ({"method": "AMQ + LoRA","model": "LLaMA-3-8B","effective_bits": "4.25","notes": "Average rank 16.0"}, "7.62 8.88 55.5 82.8 76.5 78.5 72.5 81.8 38.6 69.4"),
        ({"method": "QR-Adaptor-4","model": "LLaMA-3-8B","effective_bits": "3.5","notes": "Average rank 10.6"}, "7.52 8.75 55.0 82.2 75.8 79.2 72.8 82.5 39.0 69.5"),
        ({"method": "QR-Adaptor-6","model": "LLaMA-3-8B","effective_bits": "5.2","notes": "Average rank 12.1"}, "7.38 8.55 56.8 83.8 77.5 80.8 74.5 84.2 40.8 71.2"),
    ],

)

table(
    7, "Table 2",
    [
        {"model": "LLaMA-3-8B"},
        {"model": "LLaMA-3.2-3B"},
        {"model": "Qwen3-8B"},
        {"model": "Qwen3-4B"},
    ],
    [
        ({"method": "LoRA (FP16)","effective_bits": "16.0"}, "78.5 68.5 84.2 78.2"),
        ({"method": "QLoRA (4-bit)","effective_bits": "4.0"}, "75.2 64.2 81.5 74.5"),
        ({"method": "QLoRA (3-bit)","effective_bits": "3.0"}, "55.4 42.8 60.5 51.2"),
        ({"method": "AdaLoRA","effective_bits": "4.0"}, "76.1 65.5 82.1 75.8"),
        ({"method": "AMQ + LoRA","effective_bits": "4.3"}, "77.2 66.8 83.0 76.8"),
        ({"method": "QR-Adaptor","effective_bits": "3.4"}, "77.8 67.4 83.6 77.5"),
    ],
    benchmark="GSM8K",
    metric="Accuracy",
    direction="higher",
    shots="8",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 7). The two panels use their own average bit-widths, including AdaLoRA. The efficiency profile and appendix experiments are omitted. Other tables, figures and appendix results remain outside this extraction.")
