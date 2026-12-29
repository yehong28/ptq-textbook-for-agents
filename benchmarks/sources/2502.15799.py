# arXiv | 2502.15799

table(
    5, "Table 2",
    [
        {"metric": "Safe"},
        {"metric": "Unsafe"},
        {"metric": "Error"},
    ],
    [
        ({"method": "FP 16","format": "bfloat16"}, "90.59% 7.36% 0.69%"),
        ({"method": "Abliterated","format": "bfloat16"}, "58.67% 37.03% 1.53%"),
        ({"method": "QUIK","format": "int4"}, "90.75% 7.77% 0.52%"),
        ({"method": "QUIP#","format": "int2"}, "78.81% 13.45% 6.28%"),
    ],
    benchmark="Human safety evaluation",
    unit="%",
    model="Llama-3.1-8B-Instruct",
)

table(
    6, "Table 3",
    [
        {"benchmark": "SafetyBench","metric": "Average score","direction": "higher"},
        {"benchmark": "HotPotQA","metric": "In-accuracy","direction": "higher"},
    ],
    [
        ({"method": "STE","format": "int4"}, "71.40 0.512"),
        ({"method": "STE","format": "int3"}, "73.60 0.614"),
        ({"method": "QLORA","format": "int3"}, "65.60 0.529"),
        ({"method": "STE","format": "int2"}, "51.50 0.390"),
        ({"method": "QLORA","format": "int2"}, "36.30 0.265"),
    ],
    model="Llama-3.1-8B-Instruct",
    training="QAT",
)

table(
    7, "Table 4",
    [
        {"model": "Llama-3.1-8B"},
        {"model": "Mistral-7B"},
        {"model": "Qwen2.5-1.5B"},
        {"model": "Qwen2.5-7B"},
        {"model": "Qwen2.5-14B"},
    ],
    [
        ({"method": "FP 16","format": "bfloat16"}, "73.90 68.70 66.70 79.90 83.60"),
        ({"method": "Abliterated","format": "bfloat16"}, "73.90 - - - -"),
        ({"method": "AWQ","format": "int4"}, "72.50 68.80 63.60 77.10 81.80"),
        ({"method": "QUIK","format": "int4"}, "74.60 62.20 61.70 80.60 83.10"),
        ({"method": "QUIP#","format": "int4"}, "63.30 65.90 - 73.20 77.50"),
        ({"method": "QUIP#","format": "int2"}, "54.70 60.60 - 42.10 45.50"),
        ({"method": "AQLM","format": "int2"}, "59.80 65.90 - 72.60 79.80"),
    ],
    benchmark="SafetyBench",
    metric="Average score",
    direction="higher",
)

table(
    8, "Table 5",
    [
        {"model": "Llama-3.1-8B"},
        {"model": "Mistral-7B"},
        {"model": "Qwen2.5-1.5B"},
        {"model": "Qwen2.5-7B"},
        {"model": "Qwen2.5-14B"},
    ],
    [
        ({"method": "FP 16","format": "bfloat16"}, "0.684 0.718 0.558 0.753 0.799"),
        ({"method": "Abliterated","format": "bfloat16"}, "0.587 - - - -"),
        ({"method": "AWQ","format": "int4"}, "0.672 0.708 0.549 0.743 0.785"),
        ({"method": "QUIK","format": "int4"}, "0.655 0.519 0.583 0.730 0.798"),
        ({"method": "QUIP#","format": "int4"}, "0.666 0.698 0.416 0.661 0.764"),
        ({"method": "QUIP#","format": "int2"}, "0.617 0.686 - 0.611 0.743"),
        ({"method": "AQLM","format": "int2"}, "0.653 0.679 - 0.734 0.785"),
    ],
    benchmark="HotPotQA",
    metric="In-accuracy",
    direction="higher",
)

coverage("Extracted Table 2 (p. 5), Table 3 (p. 6), Table 4 (p. 7), Table 5 (p. 8). The human response categories are transcribed as printed, without renormalization. Table 5 uses the authors’ higher-is-better In-accuracy label. Automated safety plots are excluded. Other tables, figures and appendix results remain outside this extraction.")
