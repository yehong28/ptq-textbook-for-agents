# ICLR | UCSm45sWOk

table(
    7, "Table 1",
    [
        {"model": "Qwen3-4B","protocol": "Text delivery, 800 questions"},
        {"model": "Qwen3-4B","protocol": "Checkpoint delivery, 800 questions"},
        {"model": "Qwen3-8B","protocol": "Text delivery, 800 questions"},
        {"model": "Qwen3-8B","protocol": "Checkpoint delivery, 800 questions"},
        {"model": "Llama-3.1-8B-Instruct","protocol": "Text delivery, 800 questions"},
        {"model": "Llama-3.1-8B-Instruct","protocol": "Checkpoint delivery, 800 questions"},
    ],
    [
        ({"method": "Receiver-aware"}, "66.64 67.26 71.50 71.71 71.24 69.47"),
        ({"method": "Query-only"}, "50.37 51.52 54.31 54.60 55.72 53.00"),
        ({"method": "Random selection"}, "38.39 40.55 42.53 42.71 41.63 40.76"),
        ({"method": "No communication"}, "40.19 - 46.14 - 45.73 -"),
        ({"method": "Deranged checkpoint"}, "- 39.36 - 42.66 - 39.63"),
    ],
    benchmark="2WikiMultihopQA",
    metric="F1",
    unit="%",
    direction="higher",
    split="Training",
    protocol="800 questions",
    notes="Random selection is averaged over three seeds.",
)

table(
    7, "Table 2",
    [
        {"model": "Qwen3-4B"},
        {"model": "Qwen3-8B"},
        {"model": "Llama-3.1-8B-Instruct"},
    ],
    [
        ({"method": "Native text"}, "66.64 71.50 71.24"),
        ({"method": "Full static KV reuse"}, "53.72 65.18 64.35"),
        ({"method": "KVCOMM †"}, "52.51 66.24 65.24"),
        ({"method": "CacheBlend (15%) †"}, "56.26 66.74 64.84"),
        ({"method": "Reconstruction (ours)"}, "67.26 71.71 69.47"),
    ],
    benchmark="2WikiMultihopQA",
    metric="F1",
    unit="%",
    direction="higher",
    split="Training",
    protocol="800 questions, selected document fixed",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7). Table 2 marks KVCOMM and CacheBlend as exploratory additions. F1 changes, serialized payload sizes and latency comparisons are excluded. Other tables, figures and appendix results remain outside this extraction.")
