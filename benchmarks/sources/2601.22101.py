# arXiv | 2601.22101

table(
    9, "Table 1",
    [
        {"model": "30M"},
        {"model": "50M"},
        {"model": "100M"},
        {"model": "200M"},
        {"model": "430M"},
        {"model": "800M"},
    ],
    [
        ({"method": "BF16 w/ MW"}, "3.3238 3.1616 2.9811 2.8157 2.6464 2.5306"),
        ({"method": "FP8 w/ MW + RTN"}, "3.3248 3.1668 2.9846 2.8194 2.6490 2.5343"),
        ({"method": "FP8 w/ MW + SR"}, "3.3309 3.1719 2.9884 2.8231 2.6500 -"),
        ({"method": "FP8 w/o MW + SR"}, "3.4008 3.2563 3.1006 2.9684 2.8378 2.9471"),
        ({"method": "FP8 w/o MW ECO + RTN"}, "3.3640 3.1862 3.0025 2.8776 2.7237 2.6046"),
        ({"method": "FP8 w/o MW ECO + SR"}, "3.3317 3.1695 2.9888 2.8241 2.6544 2.5399"),
    ],
    benchmark="C4 pre-training scaling study",
    split="Validation",
    metric="Loss",
    direction="lower",
    training="100 tokens per parameter, AdamW, batch size 512, sequence length 512",
)

coverage("Extracted Table 1 (p. 9). The FP8 without master weights and with RTN baseline diverged at all six sizes. The 800M FP8 with master weights and stochastic rounding value was lost. Neither condition has a numeric score. Other tables, figures and appendix results remain outside this extraction.")
