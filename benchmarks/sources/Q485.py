# Q485 | HALO: Hadamard-Assisted Lower-Precision Optimization for LLMs

table(
    8, "Table 1",
    [
        {"benchmark": "GSM8k"},
        {"benchmark": "ViGGO"},
        {"benchmark": "SQL"},
    ],
    [
        ({"method": "Baseline","format": "BF16"}, "69.3±0.5 94.0±0.3 79.9±0.5"),
        ({"method": "SwitchBack","format": "INT8"}, "64.0±0.7 61.0±28.9 79.6±0.8"),
        ({"method": "Jetfire","format": "INT8"}, "68.2±0.6 93.6±0.4 80.2±0.6"),
        ({"method": "HALO-2","format": "INT8"}, "68.3±0.1 93.8±0.1 80.1±0.3"),
        ({"method": "SwitchBack","format": "FP6"}, "62.7±0.7 93.4±0.5 80.1±0.5"),
        ({"method": "Jetfire","format": "FP6"}, "62.8±1.1 92.9±0.2 79.7±0.5"),
        ({"method": "HALO-1","format": "FP6"}, "66.5±0.2 93.6±0.4 80.2±0.3"),
        ({"method": "SwitchBack","format": "FP8"}, "69.1±0.3 93.2±0.2 80.4±0.3"),
        ({"method": "Jetfire","format": "FP8"}, "69.3±0.4 93.1±0.3 80.2±0.3"),
        ({"method": "No-HALO","format": "FP8"}, "69.2±0.2 93.2±0.2 80.3±0.2"),
    ],
    metric="Accuracy",
    direction="higher",
    model="LLAMA3-8B",
    training="One epoch full fine-tuning, mean over five seeds",
)

coverage("Extracted Table 1 (p. 8). Accuracy includes standard errors. End-to-end speedups remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
