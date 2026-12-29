# ICLR | W1nwTn1Nsu

table(
    8, "Table 5",
    [
        {"method": "ReLog"},
        {"method": "ReLU"},
        {"method": "GELU"},
        {"method": "SiLU"},
    ],
    [
        ({"format": "FP32"}, "0.7169 0.7366 0.7304 0.7579"),
        ({"format": "BF16"}, "0.7175 0.7373 0.7301 0.7576"),
        ({"format": "FP16"}, "0.7151 0.7365 0.7297 0.7578"),
    ],
    metric="Cross-entropy loss",
    direction="lower",
    benchmark="CIFAR-10",
    model="Three-block CNN",
    protocol="30 seeds per cell",
)

table(
    9, "Table 6",
    [
        {"method": "ReLog"},
        {"method": "ReLU"},
        {"method": "GELU"},
        {"method": "SiLU"},
    ],
    [
        ({"format": "FP32"}, "75.41% 74.79% 74.89% 74.20%"),
        ({"format": "BF16"}, "75.29% 74.71% 74.88% 74.08%"),
        ({"format": "FP16"}, "75.53% 74.83% 74.82% 74.11%"),
    ],
    metric="Accuracy",
    direction="higher",
    split="test_batch",
    benchmark="CIFAR-10",
    model="Three-block CNN",
    protocol="30 seeds per cell",
)

coverage("Extracted Table 5 (p. 8), Table 6 (p. 9). The learning-rate selection control and the held-out test comparison are distinct. Recurrent stress tests, diffusion sweeps and training-time measurements are excluded. Other tables, figures and appendix results remain outside this extraction.")
