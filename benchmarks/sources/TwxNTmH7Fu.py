# ICLR | TwxNTmH7Fu

table(
    6, "Table 1",
    [
        {"metric": "Built","direction": "higher","hardware": "RTX PRO 6000","unit": "Kernels"},
        {"metric": "Accepted","direction": "higher","hardware": "RTX PRO 6000","unit": "Kernels"},
        {"metric": "Rejected","direction": "lower","hardware": "RTX PRO 6000","unit": "Kernels"},
        {"metric": "Solved","direction": "higher","hardware": "RTX PRO 6000","unit": "Kernels"},
        {"metric": "Speed","direction": "higher","hardware": "RTX 6000 Ada","unit": "×"},
        {"metric": "Speed on shared","direction": "higher","hardware": "RTX 6000 Ada","unit": "×"},
    ],
    [
        ({"model": "Claude Sonnet 5"}, "80 76 4 72 3.6 4.1"),
        ({"model": "GPT-5.6-sol"}, "79 78 1 77 5.0 4.8"),
        ({"model": "Kimi-K3"}, "82 80 2 80 4.2 4.7"),
        ({"model": "DeepSeek-V4-Pro"}, "71 71 0 71 3.6 3.9"),
        ({"model": "GLM-5.3"}, "80 79 1 79 4.6 4.8"),
        ({"model": "Qwen3.8-Max"}, "80 79 1 79 3.9 4.5"),
        ({"model": "Qwen3.5-397B-A17B"}, "52 40 12 39 3.0 -"),
        ({"model": "Qwen3.5-35B-A3B"}, "6 4 2 4 4.7 -"),
    ],
    method="First round",
    benchmark="QKernelBench",
    protocol="One request per contract across 84 contracts. Speed is relative to the portable PyTorch reference.",
)

coverage("Extracted Table 1 (p. 6). Solved requires acceptance on every declared case at three seeds. Shared speed is over the 49 common frontier-model contracts. The rule disagreement analysis is excluded. Other tables, figures and appendix results remain outside this extraction.")
