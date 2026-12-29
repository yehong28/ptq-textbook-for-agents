# Q434 | PrefixKV: Adaptive Prefix KV Cache is What Vision Instruction-Following Models Need for Efficient Generation

table(
    10, "Table 14",
    [
        {"benchmark": "LongBench"},
        {"benchmark": "Needle-in-a-HayStack"},
    ],
    [
        ({"method": "Base."}, "41.6 100"),
        ({"method": "Local"}, "32.0 30.4"),
        ({"method": "H2O"}, "35.0 49.3"),
        ({"method": "Pyramid"}, "37.1 97.3"),
        ({"method": "PrefixKV (Ours)"}, "37.5 97.6"),
    ],
    metric="Score",
    direction="higher",
    model="LLaMA-3-8B",
    notes="Compressed methods use a KV cache size budget of 128.",
)

table(
    10, "Table 15",
    [
        {"protocol": "KV budget 12.5%"},
        {"protocol": "KV budget 25%"},
        {"protocol": "KV budget 50%"},
        {"protocol": "KV budget 100%"},
    ],
    [
        ({"method": "KIVI"}, "21.8 41.2 41.6 41.6"),
        ({"method": "PrefixKV (Ours)"}, "40.2 41.1 41.5 41.6"),
    ],
    metric="Score",
    direction="higher",
    model="LLaMA-3-8B",
    benchmark="LongBench",
)

coverage("Extracted Table 14 (p. 10), Table 15 (p. 10). LLaMA results including KIVI at four memory budgets. The combined pruning and 4-bit result appears only in prose. Vision and runtime panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
