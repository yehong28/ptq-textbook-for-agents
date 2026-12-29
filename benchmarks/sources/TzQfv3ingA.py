# ICLR | TzQfv3ingA

table(
    6, "Table 1",
    [
        {"method": "FP16"},
        {"method": "INT4"},
    ],
    [
        ({"prompt": "Zero-shot"}, "0.200 0.164"),
        ({"prompt": "Zero-shot CoT"}, "0.204 0.187"),
        ({"prompt": "Concise instruction"}, "0.207 0.202"),
        ({"prompt": "Detailed instruction"}, "0.229 0.216"),
        ({"prompt": "One-shot"}, "0.169 0.187"),
        ({"prompt": "Three-shot"}, "0.191 0.227"),
        ({"prompt": "Five-shot"}, "0.191 0.202"),
    ],
    benchmark="GSM8K and MMLU high-school mathematics",
    metric="Accuracy",
    direction="higher",
    model="Llama 3",
    protocol="Average across temperatures",
)

table(
    6, "Table 2",
    [
        {"method": "FP16"},
        {"method": "INT4"},
    ],
    [
        ({"prompt": "Zero-shot"}, "0.438 0.460"),
        ({"prompt": "Zero-shot CoT"}, "0.496 0.504"),
        ({"prompt": "Concise instruction"}, "0.360 0.400"),
        ({"prompt": "Detailed instruction"}, "0.340 0.356"),
        ({"prompt": "One-shot"}, "0.242 0.333"),
        ({"prompt": "Three-shot"}, "0.269 0.298"),
        ({"prompt": "Five-shot"}, "0.267 0.260"),
    ],
    benchmark="GSM8K and MMLU high-school mathematics",
    metric="Accuracy",
    direction="higher",
    model="Phi-3",
    protocol="Average across temperatures",
)

table(
    6, "Table 3",
    [
        {"metric": "Accuracy","direction": "higher"},
        {"metric": "Parse rate","direction": "higher"},
        {"metric": "Strict contract compliance","direction": "higher"},
    ],
    [
        ({"model": "Llama 3","method": "FP16","notes": "95% Wilson intervals for accuracy and compliance [0.185, 0.213] and [0.920, 0.938]"}, "0.199 1.000 0.929"),
        ({"model": "Llama 3","method": "INT4","notes": "95% Wilson intervals for accuracy and compliance [0.184, 0.212] and [0.939, 0.955]"}, "0.198 1.000 0.948"),
        ({"model": "Phi-3","method": "FP16","notes": "95% Wilson intervals for accuracy and compliance [0.328, 0.361] and [0.097, 0.119]"}, "0.344 0.993 0.107"),
        ({"model": "Phi-3","method": "INT4","notes": "95% Wilson intervals for accuracy and compliance [0.356, 0.390] and [0.048, 0.064]"}, "0.373 0.993 0.055"),
    ],
    benchmark="GSM8K and MMLU high-school mathematics",
    protocol="Pooled across prompts and temperatures",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 3 (p. 6). Table 3 intervals are in notes. Relative changes, median length and the prompt-family breakdown of contract compliance are omitted. Other tables, figures and appendix results remain outside this extraction.")
