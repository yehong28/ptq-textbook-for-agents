# Q430 | Learning Human-Like RL Agents Through Trajectory Optimization With Action Quantization

table(
    7, "Table 1",
    [
        {"model": "BC","method": "BC"},
        {"model": "IQL","method": "IQL"},
        {"model": "IQL","method": "MAQ+IQL"},
        {"model": "SAC","method": "SAC"},
        {"model": "SAC","method": "MAQ+SAC"},
        {"model": "RLPD","method": "RLPD"},
        {"model": "RLPD","method": "MAQ+RLPD"},
    ],
    [
        ({"benchmark": "D4RL Adroit / Door","metric": "DTWs"}, "0.18±0.09 0.43±0.06 0.84±0.06 -0.39±0.10 0.80±0.08 -0.06±0.04 0.76±0.04"),
        ({"benchmark": "D4RL Adroit / Door","metric": "DTWa"}, "0.42±0.13 0.61±0.04 0.95±0.01 -0.25±0.04 0.91±0.03 0.28±0.08 0.91±0.05"),
        ({"benchmark": "D4RL Adroit / Door","metric": "WDs"}, "0.32±0.05 0.48±0.05 0.75±0.05 -0.28±0.02 0.71±0.08 -0.14±0.04 0.71±0.03"),
        ({"benchmark": "D4RL Adroit / Door","metric": "WDa"}, "0.41±0.08 0.50±0.02 0.81±0.03 -0.15±0.02 0.77±0.07 0.10±0.02 0.76±0.03"),
        ({"benchmark": "D4RL Adroit / Door","metric": "Success"}, "0.02±0.01 0.16±0.06 0.93±0.04 0.43±0.23 0.56±0.50 0.96±0.07 0.93±0.05"),
        ({"benchmark": "D4RL Adroit / Hammer","metric": "DTWs"}, "-0.16±0.07 -0.14±0.34 0.64±0.17 -1.10±0.35 0.61±0.21 -0.03±0.14 0.68±0.17"),
        ({"benchmark": "D4RL Adroit / Hammer","metric": "DTWa"}, "0.47±0.02 0.45±0.20 0.92±0.06 -0.33±0.11 0.91±0.10 0.37±0.08 0.94±0.07"),
        ({"benchmark": "D4RL Adroit / Hammer","metric": "WDs"}, "0.11±0.06 0.12±0.13 0.75±0.03 -0.44±0.09 0.64±0.12 -0.03±0.08 0.76±0.04"),
        ({"benchmark": "D4RL Adroit / Hammer","metric": "WDa"}, "0.30±0.03 0.30±0.10 0.84±0.02 -0.19±0.04 0.78±0.11 0.20±0.03 0.85±0.03"),
        ({"benchmark": "D4RL Adroit / Hammer","metric": "Success"}, "0.00±0.00 0.01±0.01 0.00±0.00 0.01±0.01 0.00±0.00 1.00±0.00 0.56±0.37"),
        ({"benchmark": "D4RL Adroit / Pen","metric": "DTWs"}, "0.53±0.13 0.34±0.09 0.55±0.17 0.06±0.20 0.58±0.17 0.48±0.24 0.54±0.18"),
        ({"benchmark": "D4RL Adroit / Pen","metric": "DTWa"}, "0.58±0.05 0.51±0.05 0.58±0.09 -0.34±0.16 0.58±0.11 0.40±0.17 0.59±0.13"),
        ({"benchmark": "D4RL Adroit / Pen","metric": "WDs"}, "0.59±0.12 0.54±0.11 0.59±0.13 0.29±0.10 0.61±0.12 0.49±0.08 0.59±0.12"),
        ({"benchmark": "D4RL Adroit / Pen","metric": "WDa"}, "0.65±0.14 0.63±0.12 0.66±0.15 0.22±0.15 0.67±0.14 0.44±0.12 0.66±0.14"),
        ({"benchmark": "D4RL Adroit / Pen","metric": "Success"}, "0.40±0.03 0.40±0.05 0.42±0.07 0.32±0.09 0.41±0.01 0.62±0.09 0.42±0.05"),
        ({"benchmark": "D4RL Adroit / Relocate","metric": "DTWs"}, "0.09±0.14 0.20±0.20 0.52±0.06 -0.55±0.20 0.25±0.19 0.03±0.13 0.27±0.14"),
        ({"benchmark": "D4RL Adroit / Relocate","metric": "DTWa"}, "0.47±0.15 0.51±0.11 0.82±0.01 -0.10±0.16 0.66±0.09 0.32±0.13 0.69±0.10"),
        ({"benchmark": "D4RL Adroit / Relocate","metric": "WDs"}, "0.27±0.15 0.36±0.06 0.47±0.07 -0.22±0.06 0.40±0.07 0.02±0.07 0.38±0.09"),
        ({"benchmark": "D4RL Adroit / Relocate","metric": "WDa"}, "0.45±0.12 0.50±0.04 0.65±0.03 -0.05±0.03 0.61±0.03 0.20±0.03 0.55±0.08"),
        ({"benchmark": "D4RL Adroit / Relocate","metric": "Success"}, "0.01±0.02 0.00±0.00 0.20±0.10 0.00±0.00 0.14±0.07 0.14±0.03 0.17±0.10"),
    ],
    direction="higher",
    notes="MAQ quantizes macro actions. Uncertainty is as printed.",
)

coverage("Extracted Table 1 (p. 7). Adroit similarity and success measures. Turing tests and human-likeness rankings appear in figures. Other tables, figures and appendix results remain outside this extraction.")
