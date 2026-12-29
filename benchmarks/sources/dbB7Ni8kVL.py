# ICLR | dbB7Ni8kVL

table(
    9, "Table 1",
    [
        {"protocol": "Bitwidth selection"},
        {"protocol": "Transformation selection"},
        {"protocol": "Granularity selection"},
        {"protocol": "Mixed selection"},
    ],
    [
        ({"method": "Random"}, "60.47 61.54 62.10 60.85"),
        ({"method": "CoverCal"}, "59.65 61.97 61.88 61.17"),
        ({"method": "ZipCal"}, "59.90 61.73 63.97 59.47"),
        ({"method": "PPCC (ours)"}, "61.88 62.16 62.47 63.01"),
    ],
    model="Llama-3.1-8B Base",
    benchmark="PIQA, WiC, ARC-C and HellaSwag average",
    metric="Avg.",
    direction="higher",
)

coverage("Extracted Table 1 (p. 9). Downstream averages across four selection settings. The caption does not identify a corpus for perplexity. Selection times are omitted. Other tables, figures and appendix results remain outside this extraction.")
