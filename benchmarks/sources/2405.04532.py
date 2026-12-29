# 2405.04532  QSERVE: W4A8KV4 QUANTIZATION AND SYSTEM CO-DESIGN FOR

table(11, "Table 2", [
    {"model":"Llama-3-8B"},
    {"model":"Llama-2-7B"},
    {"model":"Llama-2-13B"},
    {"model":"Llama-2-70B"},
    {"model":"Llama-7B"},
    {"model":"Llama-13B"},
    {"model":"Llama-30B"},
    {"model":"Mistral-7B"},
    {"model":"Mixtral-8x7B"},
    {"model":"Yi-34B"},
], [
    ({"method":"FP16"}, "6.14 5.47 4.88 3.32 5.68 5.09 4.10 5.25 3.84 4.60"),
    ({"method":"SmoothQuant","weight_bits":"8","activation_bits":"8"}, "6.28 5.54 4.95 3.36 5.73 5.13 4.23 5.29 3.89 4.69"),
    ({"method":"GPTQ-R","weight_bits":"4","activation_bits":"16","group_size":"128"}, "6.56 5.63 4.99 3.43 5.83 5.20 4.22 5.39 4.08 4.68"),
    ({"method":"AWQ","weight_bits":"4","activation_bits":"16","group_size":"128"}, "6.54 5.60 4.97 3.41 5.78 5.19 4.21 5.37 4.02 4.67"),
    ({"method":"QuaRot","weight_bits":"4","activation_bits":"4","calibration":"Printed row 1 of pair. Shading lost in text."}, "8.20 6.10 5.40 3.79 6.26 5.55 4.60 5.71 NaN NaN"),
    ({"method":"QuaRot","weight_bits":"4","activation_bits":"4","calibration":"Printed row 2 of pair. Shading lost in text."}, "8.33 6.19 5.45 3.83 6.34 5.58 4.64 5.77 NaN NaN"),
    ({"method":"QuaRot†","weight_bits":"4","activation_bits":"4","group_size":"128","calibration":"Printed row 1 of pair. Shading lost in text."}, "7.32 5.93 5.26 3.61 6.06 5.40 4.44 5.54 NaN NaN"),
    ({"method":"QuaRot†","weight_bits":"4","activation_bits":"4","group_size":"128","calibration":"Printed row 2 of pair. Shading lost in text."}, "7.51 6.00 5.31 3.64 6.13 5.43 4.48 5.58 NaN NaN"),
    ({"method":"Atom†","weight_bits":"4","activation_bits":"4","group_size":"128","calibration":"Printed row 1 of pair. Shading lost in text."}, "7.57 6.03 5.27 3.69 6.16 5.46 4.55 5.66 4.42 4.92"),
    ({"method":"Atom†","weight_bits":"4","activation_bits":"4","group_size":"128","calibration":"Printed row 2 of pair. Shading lost in text."}, "7.76 6.12 5.31 3.73 6.25 5.52 4.61 5.76 4.48 4.97"),
    ({"method":"RTN","weight_bits":"4","activation_bits":"8","kv_bits":"4"}, "9.50 6.51 5.40 3.90 6.51 5.71 4.91 6.18 5.02 6.52"),
    ({"method":"AWQ","weight_bits":"4","activation_bits":"8","kv_bits":"4"}, "7.90 6.28 5.25 3.68 6.33 5.59 4.61 5.92 4.58 5.26"),
    ({"method":"QoQ","weight_bits":"4","activation_bits":"8","kv_bits":"4"}, "6.81 5.75 5.11 3.50 5.92 5.27 4.31 5.44 4.17 4.73"),
    ({"method":"RTN","weight_bits":"4","activation_bits":"8","kv_bits":"4","group_size":"128"}, "7.25 5.99 5.19 3.70 6.23 5.46 4.56 5.59 4.39 5.49"),
    ({"method":"AWQ","weight_bits":"4","activation_bits":"8","kv_bits":"4","group_size":"128"}, "6.94 5.83 5.12 3.51 5.93 5.36 4.39 5.50 4.23 4.78"),
    ({"method":"QoQ","weight_bits":"4","activation_bits":"8","kv_bits":"4","group_size":"128"}, "6.70 5.67 5.06 3.46 5.88 5.23 4.27 5.41 4.13 4.73"),
],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
    protocol="Sequence length 2048")

coverage("Table 2 contains every perplexity value. Paired rows are distinguished by source order because the WikiText2 calibration shading is unavailable. Throughput plots and other panels are excluded.")
