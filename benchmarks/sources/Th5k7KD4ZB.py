# ICLR | Th5k7KD4ZB

table(
    9, "Table 1",
    [
        {"metric": "Throughput","direction": "higher","unit": "tokens/s"},
    ],
    [
        ({"method": "Static W 4 ×3","protocol": "Any class mix"}, "5,852"),
        ({"method": "Static W 4/8 ×3","protocol": "Any class mix"}, "4,799"),
        ({"method": "Static W 8 ×3","protocol": "Any class mix"}, "4,145"),
        ({"method": "FWP-Routed Pool","protocol": "60/20/20"}, "4,399"),
        ({"method": "FWP-Routed Pool","protocol": "33/33/33"}, "4,651"),
        ({"method": "FWP-Routed Pool","protocol": "20/20/60"}, "4,957"),
        ({"method": "FWP-Routed Pool","protocol": "60/20/20 → 20/20/60"}, "4,607"),
    ],
    benchmark="Live serving",
    model="Qwen3-30B-A3B",
    hardware="3 × A100-40GB",
    evaluator="vLLM",
)

coverage("Extracted Table 1 (p. 9). The class mix is the percentage of strict, medium and loose requests. Class-specific quality budgets, measured losses and throughput ratios are excluded. Other tables, figures and appendix results remain outside this extraction.")
