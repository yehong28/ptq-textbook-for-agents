# ICLR | a5346D02pA

table(
    5, "Table 2",
    [
        {"metric": "Action","direction": "higher"},
        {"metric": "Rule (agg.)","direction": "higher"},
        {"metric": "Rule (cond.)","direction": "higher"},
        {"metric": "Meta","direction": "higher"},
        {"metric": "Fact","direction": "higher"},
        {"metric": "Extra","direction": "higher"},
    ],
    [
        ({"model": "GPT-2 Medium (345M)"}, "98.5% 39.1% 100.0% 79.9% 100.0% 99.4%"),
        ({"model": "Qwen3-0.6B"}, "98.7% 39.2% 100.0% 79.9% 100.0% 100.0%"),
        ({"model": "LFM2.5-1.2B"}, "98.6% 39.1% 100.0% 79.9% 100.0% 93.0%"),
        ({"model": "Hermes3-3B"}, "98.7% 39.1% 100.0% 79.8% 99.9% 99.8%"),
    ],
    method="FDM",
    benchmark="FDM retrieval",
    unit="%",
    protocol="K=40, W=512",
    notes="1,500 samples per architecture. Conditional Rule uses 285 Meta=NONE samples.",
)

coverage("Extracted Table 2 (p. 5). Cross-architecture retrieval accuracy. Channel, joint retrieval, hop and partition comparisons are omitted. Other tables, figures and appendix results remain outside this extraction.")
