# arXiv | 2511.15694

table(
    3, "Table 1",
    [
        {"model": "Qwen3-0.6B"},
        {"model": "Qwen3-1.7B"},
        {"model": "Qwen3-4B"},
        {"model": "Qwen3-8B"},
    ],
    [
        ({"method": "Base"}, "0.164 0.212 0.451 0.473"),
        ({"method": "GRPO"}, "0.307 0.418 0.555 0.594"),
        ({"method": "drGRPO"}, "0.287 0.389 0.541 0.584"),
        ({"method": "STE 8-bit"}, "0.242 0.325 0.443 0.496"),
        ({"method": "PTQ BnB 8-bit","checkpoint": "GRPO"}, "0.222 0.366 0.528 0.579"),
        ({"method": "PTQ AWQ 8-bit","checkpoint": "GRPO"}, "0.22 0.364 0.526 0.583"),
        ({"method": "QLoRA 4-bit"}, "0.24 0.382 0.554 0.556"),
        ({"method": "PTQ BnB 4-bit","checkpoint": "GRPO"}, "0.223 0.369 0.527 0.581"),
        ({"method": "PTQ AWQ 4-bit","checkpoint": "GRPO"}, "0.225 0.366 0.533 0.574"),
    ],
    metric="Mean reward",
    direction="higher",
    benchmark="AIME2024, AMC, MATH500, Minerva Math and OlympiadBench",
)

table(
    4, "Table 2",
    [
        {"model": "Qwen3-4B"},
        {"model": "Qwen3-8B"},
    ],
    [
        ({"method": "GRPO","protocol": "1024 tokens for training and evaluation"}, "0.555 0.594"),
        ({"method": "GRPO","protocol": "512 tokens for training and evaluation"}, "0.487 0.540"),
    ],
    metric="Mean reward",
    direction="higher",
    benchmark="AIME2024, AMC, MATH500, Minerva Math and OlympiadBench",
)

coverage("Extracted Table 1 (p. 3), Table 2 (p. 4). The evaluation suite is listed in Section 2.1. The tables give overall reward, not a score for each dataset. Training curves and size plots are excluded. Other tables, figures and appendix results remain outside this extraction.")
