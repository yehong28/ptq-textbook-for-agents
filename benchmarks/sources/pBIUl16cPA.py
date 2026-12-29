# pBIUl16cPA  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"model":"Qwen 3 (0.6B/1.7B/4B/8B mean)","benchmark":"DH three-benchmark average","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen 3 (0.6B/1.7B/4B/8B mean)","benchmark":"PH RULER 13 tasks, 4K/8K/16K/32K","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Gemma 3 (1B/4B/12B mean)","benchmark":"DH three-benchmark average","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"Gemma 3 (1B/4B/12B mean)","benchmark":"PH RULER 13 tasks, 4K/8K/16K/32K","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","format":"BF16"}, "66.2 84.2 58.6 72.0"),
    ({"method":"NVFP4A16","format":"NVFP4A16"}, "64.7 82.0 55.4 65.9"),
    ({"method":"NVFP4","format":"NVFP4"}, "61.8 79.8 51.9 64.4"),
    ({"method":"+Format disagg.","format":"NVFP4"}, "63.7 81.1 55.0 64.7"),
    ({"method":"3-bit weight-only","format":"3-bit weight-only","weight_bits":"3"}, "61.5 79.8 51.6 64.1"),
    ({"method":"LUT3","format":"LUT3","weight_bits":"3"}, "55.4 76.3 46.7 61.4"),
    ({"method":"+Format disagg.","format":"LUT3","weight_bits":"3"}, "59.9 77.2 50.4 62.1"),
    ({"method":"+Full disagg.","format":"LUT3","weight_bits":"3"}, "61.7 80.4 51.9 65.7"),
    ({"method":"+ODP","format":"LUT3","weight_bits":"3"}, "61.7 80.4 51.9 65.7"),
    ({"method":"2-bit weight-only","format":"2-bit weight-only","weight_bits":"2"}, "38.4 64.1 33.7 52.4"),
    ({"method":"LUT2","format":"LUT2","weight_bits":"2"}, "34.8 61.3 30.8 50.8"),
    ({"method":"+Format disagg.","format":"LUT2","weight_bits":"2"}, "37.2 61.0 32.6 49.8"),
    ({"method":"+Full disagg.","format":"LUT2","weight_bits":"2"}, "45.5 76.6 38.2 61.3"),
    ({"method":"+ODP","format":"LUT2","weight_bits":"2"}, "45.5 76.6 38.2 61.3"),
],
    checkpoint="Last five QADD checkpoints for trained runs",
    notes="DH averages both reasoning modes for Qwen 3.")

table(9, "Table 2", [
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"BF16"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A16","weight_bits":"4","activation_bits":"16"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 None","weight_bits":"4","activation_bits":"4"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 Format","weight_bits":"4","activation_bits":"4"},
    {"benchmark":"MMMU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"BF16"},
    {"benchmark":"MMMU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A16","weight_bits":"4","activation_bits":"16"},
    {"benchmark":"MMMU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 None","weight_bits":"4","activation_bits":"4"},
    {"benchmark":"MMMU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 Format","weight_bits":"4","activation_bits":"4"},
], [
    ({"model":"Qwen3.8-27B"}, "84.58 82.33 81.47 81.83 74.78 71.16 69.84 70.46"),
    ({"model":"Gemma-4-31B"}, "84.92 84.51 84.07 84.17 66.84 65.36 64.81 65.94"),
    ({"model":"Muse-Glimmer-30B"}, "75.43 76.80 75.12 76.04 72.92 71.81 70.38 71.34"),
])

table(9, "Table 2", [
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A16","weight_bits":"4","activation_bits":"16"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 None","weight_bits":"4","activation_bits":"4"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 Format","weight_bits":"4","activation_bits":"4"},
    {"benchmark":"MMMU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A16","weight_bits":"4","activation_bits":"16"},
    {"benchmark":"MMMU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 None","weight_bits":"4","activation_bits":"4"},
    {"benchmark":"MMMU-Pro","metric":"Accuracy","unit":"%","direction":"higher","method":"W4A4 Format","weight_bits":"4","activation_bits":"4"},
], [
    ({"model":"Gemma-4-26B"}, "81.01 79.74 80.52 60.95 59.05 59.68"),
    ({"model":"Nemotron-3-120B"}, "82.78 82.66 82.68 - - -"),
    ({"model":"Nemotron-3-550B"}, "86.47 86.51 86.37 - - -"),
    ({"model":"Qwen3.8-2.4T †"}, "84.73 84.28 84.68 - - -"),
    ({"model":"Kimi-K3-2.8T ‡","notes":"MXFP4 instead of NVFP4"}, "85.94 85.78 85.57 79.93 79.18 79.71"),
])

table(9, "Table 2", [
    {"method":"BF16"},
    {"method":"FP8"},
], [
    ({"model":"Gemma-4-26B"}, "82.40 -"),
    ({"model":"Nemotron-3-120B"}, "83.01 -"),
    ({"model":"Nemotron-3-550B"}, "86.71 -"),
    ({"model":"Qwen3.8-2.4T †"}, "- 88.99"),
],
    benchmark="MMLU-Pro",
    metric="Accuracy",
    unit="%",
    direction="higher")

coverage("Table 1 accuracy columns preserve model-family means. Table 2 covers the absolute accuracy comparisons, including the FP8 reference. The second block of MMMU-Pro reference values is excluded because of the interleaved extraction. Allocation, speed and delta columns are omitted.")
