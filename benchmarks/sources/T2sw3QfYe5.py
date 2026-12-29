# ICLR | T2sw3QfYe5

table(
    7, "Table 1",
    [
        {"method": "Full LUT B8","benchmark": "WikiText-2"},
        {"method": "Full LUT B12","benchmark": "WikiText-2"},
        {"method": "Full LUT B16","benchmark": "WikiText-2"},
        {"method": "Full LUT B8","benchmark": "C4"},
        {"method": "Full LUT B12","benchmark": "C4"},
        {"method": "Full LUT B16","benchmark": "C4"},
    ],
    [
        ({"model": "GPT-2 S"}, "1866.2 1.011 1.000 1439.4 1.018 1.002"),
        ({"model": "GPT-2 M"}, "3213.6 1.002 1.001 1465.4 1.000 0.999"),
        ({"model": "Llama 8B"}, "- 1247.9 1126.8 - 422.2 380.5"),
        ({"model": "Qwen 14B"}, "- - 32.5 - - 18.3"),
        ({"model": "Qwen3 30B"}, "- 148.2 131.3 - 78.7 120.7"),
    ],
    metric="Perplexity ratio",
    direction="lower",
    protocol="Relative to the W16A16 linear-only baseline",
)

table(
    7, "Table 1",
    [
        {"method": "Full B16"},
        {"method": "RMS only"},
        {"method": "RMS exact"},
        {"method": "RMS B24"},
    ],
    [
        ({"model": "Llama 8B"}, "1126.8453 1126.7972 0.9993 1.0002"),
        ({"model": "Qwen 7B"}, "1496.9087 1528.4988 0.9999 0.9987"),
        ({"model": "Qwen 14B"}, "32.4609 32.6139 1.0002 0.9997"),
        ({"model": "Qwen3 30B"}, "131.3352 1.0398 1.0034 1.0014"),
    ],
    metric="Perplexity ratio",
    direction="lower",
    protocol="Relative to the W16A16 linear-only baseline",
    benchmark="WikiText-2",
)

coverage("Extracted Table 1 (p. 7). Panel (a) omits entries printed as greater than 10⁴. Panel (b) follows the operator-wise precision labels. Timing results are omitted. Other tables, figures and appendix results remain outside this extraction.")
