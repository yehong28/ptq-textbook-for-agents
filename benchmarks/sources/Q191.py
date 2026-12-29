# Q191  ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training

table(7, "Table 1", [
    {},
], [
    ({"method":"Baseline","format":"BF16"}, "56.83"),
    ({"method":"Direct PTQ","format":"MXFP4","weight_bits":"4","activation_bits":"16"}, "50.37"),
    ({"method":"Direct PTQ","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "43.96"),
    ({"method":"Direct PTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "50.13"),
],
    model="R1-Qwen-14B",
    benchmark="AIME",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(7, "Table 1", [
    {"training":"140M tokens"},
    {"training":"210M tokens"},
    {"training":"280M tokens"},
    {"training":"350M tokens"},
], [
    ({"method":"FT","format":"BF16"}, "63.70 64.17 65.46 64.79"),
    ({"method":"FT + PTQ","format":"MXFP4","weight_bits":"4","activation_bits":"16"}, "54.38 57.71 56.87 56.77"),
    ({"method":"QAT","format":"MXFP4","weight_bits":"4","activation_bits":"16"}, "59.88 61.35 61.09 62.29"),
    ({"method":"ReQATT","format":"MXFP4","weight_bits":"4","activation_bits":"16"}, "61.15 63.65 65.00 67.29"),
    ({"method":"ReQATTQ","format":"MXFP4","weight_bits":"4","activation_bits":"16"}, "61.36 65.32 66.04 66.98"),
    ({"method":"ReQATTQS","format":"MXFP4","weight_bits":"4","activation_bits":"16"}, "65.00 66.25 67.08 68.02⋆"),
    ({"method":"FT + PTQ","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "45.21 49.17 49.48 48.33"),
    ({"method":"QAT","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "54.59 55.67 54.06 58.03"),
    ({"method":"ReQATT","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "56.15 59.79 59.48 59.69"),
    ({"method":"ReQATTQ","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "59.48 62.60 64.27 64.48"),
    ({"method":"ReQATTQS","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "59.69 62.81 64.48 65.94⋆"),
    ({"method":"FT + PTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "55.00 55.83 55.21 55.73"),
    ({"method":"QAT","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "57.09 57.60 58.86 58.23"),
    ({"method":"ReQATT","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "60.32 60.42 63.13 63.12"),
    ({"method":"ReQATTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "59.79 63.44 65.94⋆ 65.21"),
    ({"method":"ReQATTQS","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "59.79 64.28 64.37 65.63"),
],
    model="R1-Qwen-14B",
    benchmark="AIME",
    metric="Accuracy",
    unit="%",
    direction="higher",
    notes="⋆ marks best accuracy per precision.")

table(7, "Table 2", [
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME-120","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Baseline","format":"BF16"}, "88.49 90.00 36.67"),
    ({"method":"FT","format":"BF16"}, "91.15 92.18 48.75"),
    ({"method":"Direct PTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "86.45 84.62 23.13"),
    ({"method":"FT + PTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "88.42 88.53 34.06"),
    ({"method":"ReQATT","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "89.38 89.80 38.34"),
    ({"method":"ReQATTQ","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "89.86 90.72 40.32"),
    ({"method":"ReQATTQS","format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "89.85 90.53 41.85"),
],
    model="R1-Llama-8B",
    protocol="350M-token fine-tuning budget")

table(7, "Table 3", [
    {"benchmark":"AIME","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Baseline","format":"BF16"}, "56.83"),
    ({"method":"FT","format":"BF16"}, "65.46"),
    ({"method":"AWQ","format":"INT4","group_size":"128","weight_bits":"4","activation_bits":"16"}, "53.02"),
    ({"method":"AWQ","format":"MXFP4","group_size":"32","weight_bits":"4","activation_bits":"16"}, "51.46"),
    ({"method":"FT + AWQ","format":"INT4","group_size":"128","weight_bits":"4","activation_bits":"16"}, "63.33"),
    ({"method":"FT + AWQ","format":"MXFP4","group_size":"32","weight_bits":"4","activation_bits":"16"}, "60.11"),
    ({"method":"QAD","format":"MXFP4","group_size":"32","weight_bits":"4","activation_bits":"16"}, "54.29"),
    ({"method":"QAT","format":"MXFP4","group_size":"32","weight_bits":"4","activation_bits":"16"}, "62.29"),
    ({"method":"ReQAT","format":"MXFP4","group_size":"32","weight_bits":"4","activation_bits":"16"}, "68.02"),
    ({"method":"ReQAT","format":"NVFP4","group_size":"16","weight_bits":"4","activation_bits":"16"}, "68.75"),
    ({"method":"QuaRot","format":"INT4","group_size":"Row","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "40.42"),
    ({"method":"FlatQuant","format":"INT4","group_size":"Row","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "49.16"),
    ({"method":"FT + QuaRot","format":"INT4","group_size":"Row","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "47.92"),
    ({"method":"FT + FlatQuant","format":"INT4","group_size":"Row","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "56.15"),
    ({"method":"QAT","format":"NVFP4","group_size":"16","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "58.86"),
    ({"method":"ReQAT","format":"NVFP4","group_size":"16","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "65.63"),
],
    model="R1-Qwen-14B")

table(9, "Table 7", [
    {"benchmark":"LiveCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16 Baseline"}, "51.68"),
    ({"method":"BF16 FT"}, "53.68"),
],
    model="R1-Qwen-14B",
    format="BF16")

table(9, "Table 7", [
    {"format":"MXFP4","weight_bits":"4","activation_bits":"16"},
    {"format":"NVFP4","weight_bits":"4","activation_bits":"4","kv_bits":"4"},
], [
    ({"method":"PTQ"}, "48.88 47.99"),
    ({"method":"QAT"}, "52.01 50.68"),
    ({"method":"ReQATTQ"}, "53.82 53.08"),
    ({"method":"ReQATTQS"}, "54.52 53.59"),
],
    model="R1-Qwen-14B",
    benchmark="LiveCodeBench",
    metric="Accuracy",
    unit="%",
    direction="higher")

coverage("Tables 1–3 and 7 include main accuracy and token-budget comparisons. Untrained baselines appear once. Tables 4–6 and the appendix remain outside this extraction.")
