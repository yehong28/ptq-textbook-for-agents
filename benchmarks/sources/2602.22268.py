# arXiv | 2602.22268

table(
    7, "Table 1",
    [
        {"benchmark": "Task average","metric": "Accuracy","direction": "higher","unit": "%"},
    ],
    [
        ({"method": "LoRA (FP16)","model": "LLaMA3.1-8B","effective_bits": "16.00","notes": "Average rank 16.00, memory 20.50 GB"}, "69.94"),
        ({"method": "LoRA (FP16)","model": "LLaMA3.2-3B","effective_bits": "16.00","notes": "Average rank 16.00, memory 10.40 GB"}, "65.40"),
        ({"method": "LoRA (FP16)","model": "Qwen2.5-7B","effective_bits": "16.00","notes": "Average rank 16.00, memory 20.20 GB"}, "71.33"),
        ({"method": "LoRA (FP16)","model": "Qwen2.5-3B","effective_bits": "16.00","notes": "Average rank 16.00, memory 10.84 GB"}, "65.53"),
        ({"method": "QLoRA (4-bit)","model": "LLaMA3.1-8B","effective_bits": "4.00","notes": "Average rank 16.00, memory 15.22 GB"}, "67.45"),
        ({"method": "QLoRA (4-bit)","model": "LLaMA3.2-3B","effective_bits": "4.00","notes": "Average rank 16.00, memory 8.90 GB"}, "64.43"),
        ({"method": "QLoRA (4-bit)","model": "Qwen2.5-7B","effective_bits": "4.00","notes": "Average rank 16.00, memory 15.60 GB"}, "69.01"),
        ({"method": "QLoRA (4-bit)","model": "Qwen2.5-3B","effective_bits": "4.00","notes": "Average rank 16.00, memory 8.16 GB"}, "62.89"),
        ({"method": "AdaLoRA (4-bit)","model": "LLaMA3.1-8B","effective_bits": "4.00","notes": "Average rank 15.84, memory 14.92 GB"}, "66.36"),
        ({"method": "AdaLoRA (4-bit)","model": "LLaMA3.2-3B","effective_bits": "4.00","notes": "Average rank 15.73, memory 8.60 GB"}, "61.88"),
        ({"method": "AdaLoRA (4-bit)","model": "Qwen2.5-7B","effective_bits": "4.00","notes": "Average rank 15.65, memory 15.40 GB"}, "69.05"),
        ({"method": "AdaLoRA (4-bit)","model": "Qwen2.5-3B","effective_bits": "4.00","notes": "Average rank 15.92, memory 8.70 GB"}, "62.51"),
        ({"method": "LoftQ (4-bit)","model": "LLaMA3.1-8B","effective_bits": "4.00","notes": "Average rank 16.00, memory 15.13 GB"}, "68.65"),
        ({"method": "LoftQ (4-bit)","model": "LLaMA3.2-3B","effective_bits": "4.00","notes": "Average rank 16.00, memory 8.83 GB"}, "64.91"),
        ({"method": "LoftQ (4-bit)","model": "Qwen2.5-7B","effective_bits": "4.00","notes": "Average rank 16.00, memory 15.33 GB"}, "69.35"),
        ({"method": "LoftQ (4-bit)","model": "Qwen2.5-3B","effective_bits": "4.00","notes": "Average rank 16.00, memory 8.21 GB"}, "62.71"),
        ({"method": "LQ-LoRA","model": "LLaMA3.1-8B","effective_bits": "3.78","notes": "Average rank 16.00, memory 20.12 GB"}, "67.82"),
        ({"method": "LQ-LoRA","model": "LLaMA3.2-3B","effective_bits": "3.85","notes": "Average rank 16.00, memory 7.12 GB"}, "63.63"),
        ({"method": "LQ-LoRA","model": "Qwen2.5-7B","effective_bits": "3.85","notes": "Average rank 16.00, memory 18.52 GB"}, "66.91"),
        ({"method": "LQ-LoRA","model": "Qwen2.5-3B","effective_bits": "3.63","notes": "Average rank 16.00, memory 7.05 GB"}, "62.86"),
        ({"method": "AMQ+LoRA","model": "LLaMA3.1-8B","effective_bits": "3.88","notes": "Average rank 16.00, memory 14.45 GB"}, "67.75"),
        ({"method": "AMQ+LoRA","model": "LLaMA3.2-3B","effective_bits": "3.91","notes": "Average rank 16.00, memory 7.22 GB"}, "63.31"),
        ({"method": "AMQ+LoRA","model": "Qwen2.5-7B","effective_bits": "3.91","notes": "Average rank 16.00, memory 14.90 GB"}, "70.71"),
        ({"method": "AMQ+LoRA","model": "Qwen2.5-3B","effective_bits": "4.00","notes": "Average rank 16.00, memory 8.17 GB"}, "62.81"),
        ({"method": "AMQ+AdaLoRA","model": "LLaMA3.1-8B","effective_bits": "3.93","notes": "Average rank 10.18, memory 14.40 GB"}, "67.63"),
        ({"method": "AMQ+AdaLoRA","model": "LLaMA3.2-3B","effective_bits": "3.96","notes": "Average rank 9.68, memory 7.25 GB"}, "63.38"),
        ({"method": "AMQ+AdaLoRA","model": "Qwen2.5-7B","effective_bits": "3.96","notes": "Average rank 10.18, memory 14.70 GB"}, "70.66"),
        ({"method": "AMQ+AdaLoRA","model": "Qwen2.5-3B","effective_bits": "3.80","notes": "Average rank 15.84, memory 8.65 GB"}, "64.88"),
        ({"method": "AutoQRA (≤4bit)","model": "LLaMA3.1-8B","effective_bits": "3.75","notes": "Average rank 10.50, memory 13.08 GB"}, "69.83"),
        ({"method": "AutoQRA (≤4bit)","model": "LLaMA3.2-3B","effective_bits": "3.64","notes": "Average rank 11.14, memory 6.72 GB"}, "65.58"),
        ({"method": "AutoQRA (≤4bit)","model": "Qwen2.5-7B","effective_bits": "3.71","notes": "Average rank 10.57, memory 11.95 GB"}, "71.35"),
        ({"method": "AutoQRA (≤4bit)","model": "Qwen2.5-3B","effective_bits": "3.72","notes": "Average rank 9.78, memory 6.45 GB"}, "66.33"),
        ({"method": "AutoQRA (optimal)","model": "LLaMA3.1-8B","effective_bits": "5.25","notes": "Average rank 12.25, memory 17.32 GB"}, "70.45"),
        ({"method": "AutoQRA (optimal)","model": "LLaMA3.2-3B","effective_bits": "5.14","notes": "Average rank 12.57, memory 8.41 GB"}, "66.16"),
        ({"method": "AutoQRA (optimal)","model": "Qwen2.5-7B","effective_bits": "5.36","notes": "Average rank 12.70, memory 17.24 GB"}, "73.19"),
        ({"method": "AutoQRA (optimal)","model": "Qwen2.5-3B","effective_bits": "5.22","notes": "Average rank 12.00, memory 8.31 GB"}, "68.05"),
    ],

)

coverage("Extracted Table 1 (p. 7). The comparison reports average accuracy alongside average precision, rank and memory. Appendix D contains per-task breakdowns. Other tables, figures and appendix results remain outside this extraction.")
