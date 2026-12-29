# ICLR | N06RTPfhCQ

table(
    7, "Table 1",
    [
        {"training": "Q0"},
        {"training": "100K labels"},
        {"training": "1M labels"},
    ],
    [
        ({"method": "Product-E8"}, "4.9885 3.5294 3.2720"),
        ({"method": "JS-E8"}, "4.6073 3.3954 3.1784"),
        ({"method": "BW16"}, "4.0133 3.3345 3.1388"),
    ],
    benchmark="Held-out set",
    metric="NLL",
    direction="lower",
    model="Qwen3-0.6B",
    format="32 bits per 16 weights",
)

table(
    7, "Table 1",
    [
        {"training": "Q0"},
        {"training": "100K labels"},
    ],
    [
        ({"method": "Product-E8"}, "4.5756 3.2448"),
        ({"method": "JS-E8"}, "3.7064 3.1073"),
        ({"method": "BW16"}, "3.5508 3.0455"),
    ],
    benchmark="Held-out set",
    metric="NLL",
    direction="lower",
    model="Llama-3.2-1B",
    format="32 bits per 16 weights",
)

table(
    8, "Table 2",
    [
        {"training": "Q0"},
        {"training": "100K labels"},
    ],
    [
        ({"method": "Fixed grid + decision-preserving"}, "4.3351 3.3057±0.0168"),
        ({"method": "CCGC + codeword init."}, "3.9668 3.9668±0.0000"),
        ({"method": "CCGC + decision-preserving"}, "3.9668 3.2946±0.0178"),
    ],
    benchmark="Held-out set",
    metric="NLL",
    direction="lower",
    model="Qwen3-0.6B",
)

table(
    8, "Table 3",
    [
        {"benchmark": "Held-out set","metric": "NLL","direction": "lower","training": "Q0"},
        {"benchmark": "Held-out set","metric": "NLL","direction": "lower","training": "1M labels"},
        {"benchmark": "Avg8-S","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "BW-QAT"}, "3.6334 2.8911±0.0017 51.90±0.05"),
        ({"method": "StableQAT"}, "13.7030 7.9188±0.1306 32.72±0.26"),
        ({"method": "ParetoQ"}, "11.5957 7.3971±0.1149 33.09±0.20"),
        ({"method": "DSQ"}, "14.1729 8.1910±0.1280 33.41±0.31"),
    ],
    model="Llama-3.2-1B",
    format="2-bit target payload",
    protocol="Matched 1M labels, three seeds",
)

table(
    9, "Table 4",
    [
        {"benchmark": "Held-out set","metric": "NLL","direction": "lower"},
        {"benchmark": "WikiText-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "C4","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Avg6","metric": "Accuracy","direction": "higher","shots": "0"},
    ],
    [
        ({"method": "FP16"}, "2.3241 9.39 13.51 66.57"),
        ({"method": "BW-QAT"}, "2.6663±0.0006 14.02±0.01 18.77±0.01 58.30±0.43"),
        ({"method": "LC-QAT (matched)"}, "2.9920±0.0001 18.90±0.00 24.16±0.00 52.17±0.06"),
    ],
    model="Qwen3-1.7B",
    protocol="Matched 1M labels, three seeds",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8), Table 3 (p. 8), Table 4 (p. 9). NLL follows the paper's held-out set. Times, hard changes and serialized rates are omitted. Other tables, figures and appendix results remain outside this extraction.")
