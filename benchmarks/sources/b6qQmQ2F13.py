# ICLR | b6qQmQ2F13

table(
    4, "Table 1",
    [
        {"method": "4-bit weights","weight_bits": "4","metric": "Weight memory"},
        {"method": "8-bit weights","weight_bits": "8","metric": "Weight memory"},
        {"method": "16-bit weights","weight_bits": "16","metric": "Weight memory"},
        {"method": "KV Cache","metric": "KV cache memory","protocol": "2k tokens"},
        {"method": "KV Cache","metric": "KV cache memory","protocol": "18k tokens"},
    ],
    [
        ({"model": "Qwen3-0.6B"}, "0.50 0.71 1.40 0.21 1.92"),
        ({"model": "Qwen3-1.7B"}, "1.26 1.93 3.78 0.21 1.92"),
        ({"model": "Qwen3-4B"}, "2.49 4.19 7.49 0.27 2.47"),
        ({"model": "Qwen3-8B"}, "5.68 8.94 15.26 0.27 2.47"),
        ({"model": "Qwen3-14B"}, "9.30 15.50 27.51 0.31 2.75"),
        ({"model": "Qwen3-32B"}, "18.01 32.66 61.02 0.49 4.39"),
    ],
    benchmark="Qwen3 memory footprint",
    direction="lower",
    unit="GB",
)

coverage("Extracted Table 1 (p. 4). The weight and KV columns describe separate quantities. No KV precision is inferred. Quality figures are omitted. Other tables, figures and appendix results remain outside this extraction.")
