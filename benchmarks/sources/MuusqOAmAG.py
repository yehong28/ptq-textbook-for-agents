# ICLR | MuusqOAmAG

table(
    9, "Table 3",
    [
        {"benchmark": "GSM8K"},
        {"benchmark": "ARC-C"},
        {"benchmark": "GPQA-D"},
        {"benchmark": "HumanEval+"},
        {"benchmark": "MBPP+"},
        {"benchmark": "Avg."},
    ],
    [
        ({"method": "Noise-free off-the-shelf","weight_bits": "16"}, "75.1±1.8 87.7±0.0 48.7±1.8 76.4±1.3 59.8±1.0 69.5±0.6"),
        ({"method": "GPTQ","weight_bits": "4","group_size": "128"}, "74.5±1.2 85.4±0.2 45.5±2.4 72.5±1.5 56.7±0.8 66.9±0.5"),
        ({"method": "OmniQuant","weight_bits": "4","group_size": "128"}, "63.1±2.8 85.5±0.0 46.1±1.2 73.8±1.3 59.9±0.9 65.7±0.4"),
        ({"method": "WARP+ (uniform)","weight_bits": "4","group_size": "128"}, "81.6±1.1 86.2±0.1 45.1±2.1 78.2±1.7 60.8±0.9 70.4±0.6"),
        ({"method": "WARP+ (exact)","weight_bits": "4","group_size": "128"}, "71.2±1.8 85.0±0.1 44.1±3.5 75.7±1.0 58.6±1.7 66.9±0.6"),
        ({"method": "GPTQ","weight_bits": "3","group_size": "128"}, "26.5±2.0 76.0±0.2 29.0±1.7 55.4±2.6 48.5±2.4 47.1±0.7"),
        ({"method": "OmniQuant","weight_bits": "3","group_size": "128"}, "19.4±0.8 82.4±0.1 33.5±1.0 57.9±0.8 52.8±0.7 49.2±0.3"),
        ({"method": "WARP+ (uniform)","weight_bits": "3","group_size": "128"}, "54.3±1.3 78.1±0.0 24.5±3.9 58.9±2.9 45.2±0.8 52.2±1.2"),
        ({"method": "WARP+ (exact)","weight_bits": "3","group_size": "128"}, "70.7±1.7 82.0±0.0 30.7±2.5 66.2±0.7 52.1±1.8 60.3±0.7"),
    ],
    metric="Accuracy",
    direction="higher",
    model="Qwen3-4B",
    format="BF16 activations",
    protocol="Mean ± one standard deviation over 5 evaluation seeds",
)

coverage("Extracted Table 3 (p. 9). The weight-only comparison includes the noise-free model. Analog in-memory computing experiments are excluded. Other tables, figures and appendix results remain outside this extraction.")
