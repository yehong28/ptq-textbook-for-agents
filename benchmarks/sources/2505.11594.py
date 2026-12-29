# arXiv | 2505.11594

table(
    7, "Table 2",
    [
        {"metric": "CLIPSIM","direction": "higher"},
        {"metric": "CLIP-T","direction": "higher"},
        {"metric": "VQA-a","direction": "higher"},
        {"metric": "VQA-t","direction": "higher"},
        {"metric": "FScore","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision (16bit)","model": "CogvideoX"}, "0.1865 0.9968 70.476 69.875 4.780"),
        ({"method": "SageAttention2 (8bit)","model": "CogvideoX"}, "0.1880 0.9969 69.414 70.750 4.534"),
        ({"method": "SageAttention3 (4bit)","model": "CogvideoX"}, "0.1881 0.9969 69.860 70.364 4.035"),
        ({"method": "Full-Precision (16bit)","model": "HunyuanVideo"}, "0.1838 0.9993 68.998 78.891 1.4793"),
        ({"method": "SageAttention2 (8bit)","model": "HunyuanVideo"}, "0.1836 0.9993 69.497 77.019 1.4741"),
        ({"method": "SageAttention3 (4bit)","model": "HunyuanVideo"}, "0.1866 0.9993 70.552 75.440 1.232"),
        ({"method": "Full-Precision (16bit)","model": "Mochi"}, "0.1828 0.9990 61.9840 61.0000 1.8042"),
        ({"method": "SageAttention2 (8bit)","model": "Mochi"}, "0.1819 0.9990 61.0093 60.3732 1.7539"),
        ({"method": "SageAttention3 (4bit)","model": "Mochi"}, "0.1800 0.9993 61.863 59.429 1.649"),
    ],
    benchmark="Open-Sora prompt sets",
)

table(
    7, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "CLIP","direction": "higher"},
        {"metric": "IR","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision (16bit)","model": "Flux"}, "162.812 146.980 31.409 0.91"),
        ({"method": "SageAttention2 (8bit)","model": "Flux"}, "163.107 146.213 31.436 0.90"),
        ({"method": "SageAttention3 (4bit)","model": "Flux"}, "162.121 142.839 31.450 0.94"),
        ({"method": "Full-Precision (16bit)","model": "Stable-Diffusion3.5"}, "166.421 146.379 31.93 0.93"),
        ({"method": "SageAttention2 (8bit)","model": "Stable-Diffusion3.5"}, "164.986 148.557 32.01 0.93"),
        ({"method": "SageAttention3 (4bit)","model": "Stable-Diffusion3.5"}, "166.102 145.587 32.01 0.92"),
    ],
    benchmark="COCO annotations",
)

table(
    8, "Table 3",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "DROP","metric": "F1","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher"},
        {"benchmark": "HELLASWAG","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "BF16","model": "Qwen2.5 (1.5B)"}, "0.521 0.733 0.569 0.905"),
        ({"method": "SageBwd","model": "Qwen2.5 (1.5B)"}, "0.520 0.734 0.574 0.911"),
        ({"method": "BF16","model": "Qwen2.5 (3B)"}, "0.601 0.785 0.640 0.944"),
        ({"method": "SageBwd","model": "Qwen2.5 (3B)"}, "0.607 0.782 0.653 0.943"),
        ({"method": "BF16","model": "Llama3.2 (1B)"}, "0.259 0.641 0.464 0.828"),
        ({"method": "SageBwd","model": "Llama3.2 (1B)"}, "0.268 0.637 0.458 0.823"),
    ],

)

table(
    9, "Table 5",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "Qwen2.5-1.5B","method": "BF16 Fine-tuning"}, "0.4912 0.4688"),
        ({"model": "Qwen2.5-1.5B","method": "SageBwd Fine-tuning"}, "0.5232 0.4934"),
        ({"model": "Qwen2.5-3B","method": "BF16 Fine-tuning"}, "0.5860 0.6000"),
        ({"model": "Qwen2.5-3B","method": "SageBwd Fine-tuning"}, "0.5945 0.6032"),
    ],
    protocol="FP4 inference after fine-tuning",
)

table(
    10, "Table 8",
    [
        {"benchmark": "GSM8K","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "Qwen2.5-1.5B","method": "INT8 Fine-tuning"}, "0.5232 0.4934"),
        ({"model": "Qwen2.5-1.5B","method": "FP8 Fine-tuning"}, "0.5031 0.4689"),
        ({"model": "Qwen2.5-3B","method": "INT8 Fine-tuning"}, "0.5945 0.6032"),
        ({"model": "Qwen2.5-3B","method": "FP8 Fine-tuning"}, "0.5868 0.5907"),
    ],
    protocol="SageBwd fine-tuning",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8), Table 5 (p. 9), Table 8 (p. 10). Appendix A.3 identifies the image and video benchmarks. Fine-tuning comparisons use separate panels for Table 3, FP4 inference and SageBwd data types. Kernel and gradient diagnostics are excluded. Other tables, figures and appendix results remain outside this extraction.")
