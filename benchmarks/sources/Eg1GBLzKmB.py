# Eg1GBLzKmB  Under review as a conference paper at ICLR 2027

table(8, "Table 7", [
    {"model":"Qwen-3.5 9B","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen-3.5 9B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen-3.5 9B","benchmark":"GPQA","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"model":"Qwen-3.5 9B","benchmark":"AIME","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"model":"Qwen-3.5 9B","benchmark":"RULER","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Nemotron-H 8B","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Nemotron-H 8B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Nemotron-H 8B","benchmark":"GPQA","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"model":"Nemotron-H 8B","benchmark":"AIME","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"model":"Nemotron-H 8B","benchmark":"RULER","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Kimi-Linear 48B-A3B","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Kimi-Linear 48B-A3B","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Kimi-Linear 48B-A3B","benchmark":"GPQA","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"model":"Kimi-Linear 48B-A3B","benchmark":"AIME","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"model":"Kimi-Linear 48B-A3B","benchmark":"RULER","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP32 state","weight_bits":"16","activation_bits":"16","protocol":"32-bit recurrent state"}, "95.9 82.6 80.1 82.3 94.6 92.3 70.6 54.1 51.2 88.0 89.1 70.3 63.5 63.6 93.7"),
    ({"method":"QReS","weight_bits":"16","activation_bits":"16","protocol":"8-bit recurrent state"}, "96.4 82.1 79.4 79.5 94.7 92.0 69.8 53.1 49.2 88.3 89.2 69.3 62.1 60.8 93.8"),
    ({"method":"FP32 state","weight_bits":"8","activation_bits":"16","protocol":"32-bit recurrent state"}, "96.5 82.5 80.1 83.1 94.6 92.9 70.4 54.0 51.7 88.4 89.8 70.4 63.9 64.3 93.5"),
    ({"method":"QReS","weight_bits":"8","activation_bits":"16","protocol":"8-bit recurrent state"}, "96.0 81.8 79.2 80.7 94.5 92.5 70.2 52.9 48.0 88.2 89.6 69.8 63.4 62.6 94.0"),
    ({"method":"FP32 state","weight_bits":"8","activation_bits":"8","protocol":"32-bit recurrent state"}, "96.8 82.4 80.3 82.1 94.6 93.3 70.3 54.8 50.9 88.4 88.9 70.1 63.3 62.3 93.7"),
    ({"method":"QReS","weight_bits":"8","activation_bits":"8","protocol":"8-bit recurrent state"}, "96.5 82.8 79.1 80.4 94.7 92.6 69.8 52.9 48.2 88.5 88.4 70.3 62.9 62.9 93.9"),
    ({"method":"FP32 state","weight_bits":"4","activation_bits":"8","protocol":"32-bit recurrent state"}, "97.1 80.7 75.0 73.5 94.9 90.9 67.8 49.0 43.3 85.4 86.4 65.9 53.6 56.9 93.4"),
    ({"method":"QReS","weight_bits":"4","activation_bits":"8","protocol":"8-bit recurrent state"}, "96.1 80.4 73.8 70.1 94.8 91.8 66.9 49.1 38.8 85.1 88.9 65.8 54.7 55.2 93.3"),
])

coverage("Table 7 covers all W/A/S combinations across the three recurrent models. Recurrent state widths are separate from KV precision. The early diagnostics and figure-only sweeps are excluded.")
