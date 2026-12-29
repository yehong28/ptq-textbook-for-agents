# 2406.09904  QQQ: Quality Quattuor-Bit Quantization for Large Language Models

table(6, "Table 1", [
    {"model":"LLaMA-1-7B"},
    {"model":"LLaMA-1-13B"},
    {"model":"LLaMA-1-30B"},
    {"model":"LLaMA-2-7B"},
    {"model":"LLaMA-2-13B"},
    {"model":"LLaMA-2-70B"},
    {"model":"LLaMA-3-8B"},
], [
    ({"method":"FP16"}, "5.68 5.09 4.10 5.47 4.88 3.32 6.14"),
    ({"method":"SmoothQuant","weight_bits":"8","activation_bits":"8"}, "5.78 5.17 4.28 5.58 4.93 3.39 6.25"),
    ({"method":"GPTQ-g128","weight_bits":"4","activation_bits":"16","group_size":"128"}, "5.83 5.20 4.22 5.63 4.99 3.43 6.56"),
    ({"method":"AWQ-g128","weight_bits":"4","activation_bits":"16","group_size":"128"}, "5.78 5.19 4.21 5.60 4.97 3.41 6.54"),
    ({"method":"Atom-g128","weight_bits":"4","activation_bits":"4","group_size":"128"}, "6.25 5.52 4.61 6.12 5.31 3.73 7.76"),
    ({"method":"QoQ","weight_bits":"4","activation_bits":"8"}, "5.93 5.28 4.34 5.75 5.12 3.52 6.89"),
    ({"method":"QoQ-g128","weight_bits":"4","activation_bits":"8","group_size":"128"}, "5.89 5.25 4.28 5.70 5.08 3.47 6.76"),
    ({"method":"QQQ","weight_bits":"4","activation_bits":"8"}, "6.19 5.43 4.61 5.95 5.21 3.68 7.41"),
    ({"method":"QQQ-g128","weight_bits":"4","activation_bits":"8","group_size":"128"}, "5.87 5.24 4.30 5.71 5.01 3.50 6.64"),
],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower")

table(6, "Table 2", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"LLaMA-2-7B","method":"FP16"}, "79.05 74.58 46.25 76.05 68.98 68.98"),
    ({"model":"LLaMA-2-7B","method":"Atom-g128","weight_bits":"4","activation_bits":"4","group_size":"128"}, "75.14 52.99 38.40 69.37 62.75 59.73"),
    ({"model":"LLaMA-2-7B","method":"QoQ","weight_bits":"4","activation_bits":"8"}, "77.64 72.81 43.60 74.00 68.03 67.22"),
    ({"model":"LLaMA-2-7B","method":"QoQ-g128","weight_bits":"4","activation_bits":"8","group_size":"128"}, "78.07 73.32 44.80 74.98 68.59 67.95"),
    ({"model":"LLaMA-2-7B","method":"QQQ","weight_bits":"4","activation_bits":"8"}, "77.42 69.15 42.15 73.54 65.98 65.65"),
    ({"model":"LLaMA-2-7B","method":"QQQ-g128","weight_bits":"4","activation_bits":"8","group_size":"128"}, "78.51 72.94 44.37 74.53 67.01 67.47"),
    ({"model":"LLaMA-2-13B","method":"FP16"}, "80.52 77.44 49.06 79.38 72.22 71.72"),
    ({"model":"LLaMA-2-13B","method":"Atom-g128","weight_bits":"4","activation_bits":"4","group_size":"128"}, "76.50 57.49 42.32 73.84 67.40 63.51"),
    ({"model":"LLaMA-2-13B","method":"QoQ","weight_bits":"4","activation_bits":"8"}, "79.71 75.97 48.38 77.80 70.96 70.56"),
    ({"model":"LLaMA-2-13B","method":"QoQ-g128","weight_bits":"4","activation_bits":"8","group_size":"128"}, "79.43 77.06 48.81 78.35 70.48 70.83"),
    ({"model":"LLaMA-2-13B","method":"QQQ","weight_bits":"4","activation_bits":"8"}, "79.43 74.75 48.12 77.27 70.32 69.98"),
    ({"model":"LLaMA-2-13B","method":"QQQ-g128","weight_bits":"4","activation_bits":"8","group_size":"128"}, "79.98 76.64 48.55 78.63 71.82 71.13"),
],
    protocol="Sequence length 2048")

coverage("Tables 1–2 include all WikiText2 and zero-shot results for the reported LLaMA sizes. Other quantization settings and timing studies are excluded.")
