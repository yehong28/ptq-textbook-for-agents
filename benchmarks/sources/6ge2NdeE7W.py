# 6ge2NdeE7W  Under review as a conference paper at ICLR 2027

table(7, "Table 2", [
    {"benchmark":"SWE","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"τ-bench Airline","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"τ-bench Retail","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","kv_bits":"16.00"}, "23.2±1.9 43.0±5.0 35.4±0.9"),
    ({"method":"SAW","kv_bits":"4.25"}, "21.8±1.8 36.5±4.1 35.2±3.8"),
    ({"method":"NVFP4","kv_bits":"4.50"}, "18.6±1.7 34.5±6.6 33.1±3.8"),
    ({"method":"SealKV K2V2","kv_bits":"2.41"}, "22.4±1.6 35.5±3.4 35.1±2.6"),
    ({"method":"SealKV K4V2","kv_bits":"3.41"}, "23.4±1.7 38.0±2.3 36.4±2.9"),
    ({"method":"SealKV K4V4","kv_bits":"4.41"}, "22.6±1.9 42.5±4.7 35.5±3.4"),
],
    model="Qwen3-Coder-30B-A3B",
    notes="Bits per KV value. Subscript uncertainties retained.")

table(8, "Table 3", [
    {"model":"GPT-OSS-20B","benchmark":"AIME-25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-OSS-20B","benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-OSS-20B","benchmark":"NIAH 16K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-OSS-20B","benchmark":"NIAH 32K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-OSS-120B","benchmark":"AIME-25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-OSS-120B","benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-OSS-120B","benchmark":"NIAH 16K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-OSS-120B","benchmark":"NIAH 32K","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16","kv_bits":"16.00"}, "89.2 73.0 96.6 86.6 95.0 80.3 99.0 83.9"),
    ({"method":"FP8","kv_bits":"8.00"}, "85.0 72.3 94.3 88.3 92.5 79.8 91.3 82.3"),
    ({"method":"SAW-INT4","kv_bits":"4.50"}, "78.3 70.5 88.7 76.3 73.3 77.0 84.1 61.1"),
    ({"method":"TQ-4bit","kv_bits":"4.25"}, "77.9 68.7 87.8 77.5 73.3 74.7 79.1 55.7"),
    ({"method":"NVFP4","kv_bits":"4.50"}, "75.4 70.5 87.8 76.6 70.0 73.2 70.1 48.2"),
    ({"method":"SealKV","kv_bits":"4.52"}, "90.8 73.0 95.0 86.0 94.2 80.4 98.0 83.0"),
])

coverage("Tables 2 and 3 include agentic accuracy with uncertainty, reasoning and retrieval. Relative BMS deltas, KL divergence, theoretical rates and speed plots are omitted.")
