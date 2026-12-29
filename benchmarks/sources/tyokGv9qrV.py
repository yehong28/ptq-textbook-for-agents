# ICLR | tyokGv9qrV

table(
    6, "Table 4",
    [
        {"benchmark": "GPQA","metric": "Exact-match accuracy","direction": "higher"},
        {"benchmark": "GSM8K","metric": "Exact-match accuracy","direction": "higher"},
        {"benchmark": "MATH500","metric": "Exact-match accuracy","direction": "higher"},
        {"benchmark": "HumanEval","metric": "pass@1","direction": "higher"},
        {"benchmark": "MBPP","metric": "pass@1","direction": "higher"},
        {"benchmark": "Avg.","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"model": "Llama3-8B","method": "AR(FP16)","format": "FP16","protocol": "Reference","notes": "15.0 GB model weight memory."}, "15.2 85.2 50.0 67.7 62.5 56.1"),
        ({"model": "Llama3-8B","method": "SD(FP16)","format": "FP16","protocol": "Reference","notes": "15.8 GB model weight memory."}, "15.2 85.2 50.0 67.7 62.5 56.1"),
        ({"model": "Llama3-8B","method": "AR(INT4)","format": "INT4","protocol": "First INT4 group","notes": "5.3 GB model weight memory."}, "18.2 82.0 50.0 65.9 58.6 54.9"),
        ({"model": "Llama3-8B","method": "SD(INT4)","format": "INT4","protocol": "First INT4 group","notes": "6.1 GB model weight memory."}, "18.2 82.0 50.0 65.9 58.6 54.9"),
        ({"model": "Llama3-8B","method": "LM(INT4)","format": "INT4","protocol": "First INT4 group","notes": "5.6 GB model weight memory."}, "18.2 82.0 50.0 65.9 58.6 54.9"),
        ({"model": "Llama3-8B","method": "AR(INT4)","format": "INT4","protocol": "Second INT4 group","notes": "5.4 GB model weight memory."}, "16.2 87.5 48.4 66.5 59.4 55.6"),
        ({"model": "Llama3-8B","method": "SD(INT4)","format": "INT4","protocol": "Second INT4 group","notes": "6.2 GB model weight memory."}, "16.2 87.5 48.4 66.5 59.4 55.6"),
        ({"model": "Llama3-8B","method": "LM(INT4)","format": "INT4","protocol": "Second INT4 group","notes": "5.6 GB model weight memory."}, "16.2 87.5 48.4 66.5 59.4 55.6"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "AR(FP16)","format": "FP16","protocol": "Reference","notes": "15.0 GB model weight memory."}, "3.0 78.9 58.6 41.5 42.2 44.8"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "SD(FP16)","format": "FP16","protocol": "Reference","notes": "15.8 GB model weight memory."}, "3.0 78.9 58.6 41.5 42.2 44.8"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "AR(INT4)","format": "INT4","protocol": "First INT4 group","notes": "5.3 GB model weight memory."}, "3.0 72.7 54.7 39.0 39.1 41.7"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "SD(INT4)","format": "INT4","protocol": "First INT4 group","notes": "6.1 GB model weight memory."}, "3.0 72.7 54.7 39.0 39.1 41.7"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "LM(INT4)","format": "INT4","protocol": "First INT4 group","notes": "5.6 GB model weight memory."}, "3.0 72.7 54.7 39.0 39.1 41.7"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "AR(INT4)","format": "INT4","protocol": "Second INT4 group","notes": "5.4 GB model weight memory."}, "4.0 75.8 58.6 39.6 40.6 43.7"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "SD(INT4)","format": "INT4","protocol": "Second INT4 group","notes": "6.2 GB model weight memory."}, "4.0 75.8 58.6 39.6 40.6 43.7"),
        ({"model": "DeepSeek-R1-distill-Llama-8B","method": "LM(INT4)","format": "INT4","protocol": "Second INT4 group","notes": "5.6 GB model weight memory."}, "4.0 75.8 58.6 39.6 40.6 43.7"),
    ],
    unit="%",
)

coverage("Extracted Table 4 (p. 6). Accuracy panel. Rotated GPTQ and AWQ labels are detached in the extract, so the two INT4 groups retain their printed order without assigning a codec. Throughput, speedup and acceptance lengths are omitted. Other tables, figures and appendix results remain outside this extraction.")
