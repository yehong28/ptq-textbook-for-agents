# Q485 | HALO: Hadamard-Assisted Lower-Precision Optimization for LLMs

table(
    8, "Table 1",
    [
        {"benchmark": "GSM8k"},
        {"benchmark": "ViGGO"},
        {"benchmark": "SQL"},
    ],
    [
        ({"method": "Baseline","format": "BF16"}, "69.3 94.0 79.9"),
        ({"method": "SwitchBack","format": "INT8"}, "64.0 61.0 79.6"),
        ({"method": "Jetfire","format": "INT8"}, "68.2 93.6 80.2"),
        ({"method": "HALO-2","format": "INT8"}, "68.3 93.8 80.1"),
        ({"method": "SwitchBack","format": "FP6"}, "62.7 93.4 80.1"),
        ({"method": "Jetfire","format": "FP6"}, "62.8 92.9 79.7"),
        ({"method": "HALO-1","format": "FP6"}, "66.5 93.6 80.2"),
        ({"method": "SwitchBack","format": "FP8"}, "69.1 93.2 80.4"),
        ({"method": "Jetfire","format": "FP8"}, "69.3 93.1 80.2"),
        ({"method": "No-HALO","format": "FP8"}, "69.2 93.2 80.3"),
    ],
    metric="Accuracy",
    direction="higher",
    model="LLAMA3-8B",
    training="One epoch full fine-tuning, mean over five seeds",
)

coverage("Extracted Table 1 (p. 8). Central accuracy values only. Standard errors and end-to-end speedups remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
