# Q359 | SDP4Bit: Toward 4-bit Communication Quantization in Sharded Data Parallelism for LLM Training

table(
    8, "Table 1",
    [
        {"method": "Baseline"},
        {"method": "qW"},
        {"method": "qWD"},
        {"method": "TLq"},
        {"method": "TLq-HS"},
        {"method": "SDP4Bit"},
    ],
    [
        ({"model": "GPT 125M"}, "2.29392 2.57312 2.29274 2.30479 2.29528 2.29590"),
        ({"model": "GPT 350M"}, "2.08719 2.27405 2.08730 2.09551 2.08912 2.08964"),
        ({"model": "GPT 1.3B"}, "1.92774 2.04608 1.92881 1.95075 1.93134 1.93238"),
    ],
    benchmark="Pile",
    split="validation",
    metric="Final loss",
    direction="lower",
)

table(
    9, "Table 2",
    [
        {"method": "Baseline","hardware": "4xA100, 16 nodes (Slingshot 10)"},
        {"method": "SDP4Bit","hardware": "4xA100, 16 nodes (Slingshot 10)"},
        {"method": "Baseline","hardware": "8xH800, 16 nodes (InfiniBand)"},
        {"method": "SDP4Bit","hardware": "8xH800, 16 nodes (InfiniBand)"},
    ],
    [
        ({"model": "GPT 1.3B"}, "24.1 57.6 69.1 106.0"),
        ({"model": "GPT 2.7B"}, "24.0 58.4 71.9 116.9"),
        ({"model": "GPT 6.7B"}, "10.8 37.1 26.2 77.9"),
        ({"model": "GPT 13B"}, "9.7 26.0 13.9 53.5"),
        ({"model": "GPT 18B"}, "10.2 29.8 14.5 59.2"),
    ],
    benchmark="End-to-end throughput",
    metric="Throughput",
    unit="TFLOPs",
    direction="higher",
)

table(
    9, "Table 3",
    [
        {},
    ],
    [
        ({"method": "Baseline"}, "2.29392"),
        ({"method": "TLq-HS","group_size": "64"}, "2.29537"),
        ({"method": "TLq-HS","group_size": "128"}, "2.29528"),
        ({"method": "TLq-HS","group_size": "512"}, "2.29670"),
        ({"method": "qWD","group_size": "1024"}, "2.29338"),
        ({"method": "qWD","group_size": "2048"}, "2.29274"),
        ({"method": "qW","group_size": "32"}, "2.39580"),
        ({"method": "qW","group_size": "128"}, "2.44712"),
        ({"method": "qW","group_size": "2048"}, "2.57312"),
    ],
    benchmark="Pile",
    split="validation",
    metric="Final loss",
    direction="lower",
    model="GPT-125M",
)

table(
    9, "Table 4",
    [
        {"metric": "Gradient communication time","unit": "ms","direction": "lower"},
        {"metric": "Throughput","unit": "TFLOPs","direction": "higher"},
    ],
    [
        ({"method": "Baseline"}, "379.3 24.4"),
        ({"method": "TLq-HS"}, "45.9 43.3"),
        ({"method": "ULq"}, "45.0 43.3"),
        ({"method": "SDP4Bit"}, "45.8 58.5"),
    ],
    benchmark="GPT training",
    model="GPT-1.3B",
    hardware="32 A100",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 9), Table 3 (p. 9), Table 4 (p. 9). Central throughput and communication values only. Speedup ratios and standard deviations are omitted. Other tables, figures and appendix results remain outside this extraction.")
