# ICLR | znwlEJDy1v

table(
    9, "Table 5",
    [
        {"benchmark": "MLC-EN","metric": "Word error rate"},
        {"benchmark": "MLC-FR","metric": "Word error rate"},
        {"benchmark": "MLC-IT","metric": "Word error rate"},
        {"benchmark": "MLC-KO","metric": "Character error rate"},
        {"benchmark": "Fleurs-en","metric": "Word error rate"},
        {"benchmark": "Fleurs-zh","metric": "Character error rate"},
        {"benchmark": "Libri-clean","metric": "Word error rate"},
        {"benchmark": "Libri-other","metric": "Word error rate"},
        {"benchmark": "TED-LIUM","metric": "Word error rate"},
        {"benchmark": "AMI-ihm","metric": "Word error rate"},
    ],
    [
        ({"model": "Parakeet-TDT-0.6B-v3","method": "Reference","hardware": "GPU"}, "8.45 60.53 16.13 - 6.61 - 1.93 3.60 2.78 21.09"),
        ({"model": "Whisper large-v3","method": "Reference","hardware": "GPU"}, "9.36 27.48 16.50 12.81 5.64 7.48 1.91 3.58 3.86 23.32"),
        ({"model": "Whisper large-v3-turbo","method": "Reference","hardware": "GPU"}, "9.45 27.35 17.33 14.09 6.07 8.03 2.00 3.92 3.49 23.51"),
        ({"model": "SenseVoice-Small","method": "Reference","hardware": "GPU"}, "11.21 - - 14.59 9.11 7.61 3.41 7.40 4.19 24.95"),
        ({"model": "Fun-ASR-Nano-2512","method": "Reference","hardware": "GPU"}, "9.75 - - - 6.34 6.42 1.73 4.31 3.49 24.97"),
        ({"model": "VibeVoice-ASR","method": "FP16","hardware": "CPU"}, "8.56 20.03 17.90 12.32 6.27 7.21 2.02 4.10 3.16 24.20"),
        ({"model": "VibeVoice-ASR","method": "Quantized","hardware": "CPU","mixed_precision": "W2A8 transformer, INT8 acoustic stack"}, "8.88 20.98 17.32 13.13 6.56 7.53 2.08 4.73 3.47 25.35"),
    ],
    direction="lower",
    unit="%",
    notes="GPU reference systems use default framework precision. Dashes denote languages not claimed.",
)

coverage("Extracted Table 5 (p. 9). All ten corpora and seven system configurations. Runtime, size and activation handling panels are excluded. Other tables, figures and appendix results remain outside this extraction.")
