# Q167  Which Heads Matter for Reasoning? RL-Guided KV Cache Compression

table(6, "Table 1", [
    {"method":"RLKV"},
], [
    ({"model":"Llama-3.1-8B-R1","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta −2.4"}, "86.8"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +1.0"}, "90.1"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta −0.7"}, "94.4"),
    ({"model":"Llama-3.1-8B-R1","benchmark":"Math500","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +1.6"}, "84.6"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"Math500","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta −1.8"}, "86.0"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"Math500","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.6","notes":"Delta −2.0"}, "75.6"),
    ({"model":"Llama-3.1-8B-R1","benchmark":"AIME24","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +3.3"}, "40.0"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"AIME24","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.2","notes":"Delta +6.7"}, "50.0"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"AIME24","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +6.7"}, "50.0"),
    ({"model":"Llama-3.1-8B-R1","benchmark":"MBPP","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +1.2"}, "63.8"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"MBPP","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.2","notes":"Delta +0.0"}, "63.2"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"MBPP","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta −0.2"}, "81.0"),
    ({"model":"Llama-3.1-8B-R1","benchmark":"MMLU-Pro Chem.","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta −0.2"}, "40.0"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"MMLU-Pro Chem.","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +2.2"}, "53.2"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"MMLU-Pro Chem.","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +5.8"}, "74.2"),
    ({"model":"Llama-3.1-8B-R1","benchmark":"MMLU-Pro CS","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.2","notes":"Delta +0.7"}, "47.8"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"MMLU-Pro CS","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.5","notes":"Delta −2.7"}, "50.7"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"MMLU-Pro CS","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.6","notes":"Delta +7.0"}, "60.7"),
    ({"model":"Llama-3.1-8B-R1","benchmark":"MMLU-Pro Law","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.6","notes":"Delta −1.2"}, "21.8"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"MMLU-Pro Law","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.5","notes":"Delta +0.2"}, "13.0"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"MMLU-Pro Law","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.6","notes":"Delta +6.0"}, "32.0"),
    ({"model":"Llama-3.1-8B-R1","benchmark":"MMLU-Pro Phys.","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta −1.0"}, "40.0"),
    ({"model":"Qwen-2.5-7B-R1","benchmark":"MMLU-Pro Phys.","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta −2.4"}, "51.2"),
    ({"model":"Qwen-3-4B-Thinking","benchmark":"MMLU-Pro Phys.","metric":"Accuracy","unit":"%","direction":"higher","protocol":"Near-lossless threshold sp = 0.4","notes":"Delta +2.0"}, "71.8"),
])

table(6, "Table 2", [
    {"benchmark":"LongReason","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full"}, "49.25"),
],
    model="Llama-3.1-8B-R1")

table(6, "Table 2", [
    {"protocol":"sp = 0.2"},
    {"protocol":"sp = 0.4"},
    {"protocol":"sp = 0.6"},
    {"protocol":"sp = 0.8"},
], [
    ({"method":"R-KV"}, "0.0 0.0 0.0 0.0"),
    ({"method":"DuoAttention"}, "49.5 48.75 35.25 1.5"),
    ({"method":"KVZip"}, "48.0 49.0 36.0 4.75"),
    ({"method":"RLKV (Ours)"}, "50.5 52.5 45.25 15.0"),
],
    benchmark="LongReason",
    metric="Accuracy",
    unit="%",
    direction="higher",
    model="Llama-3.1-8B-R1",
    notes="70K context length.")

table(6, "Table 2", [
    {"benchmark":"LongReason","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full"}, "70.25"),
],
    model="Qwen-3-4B-Thinking")

table(6, "Table 2", [
    {"protocol":"sp = 0.2"},
    {"protocol":"sp = 0.4"},
    {"protocol":"sp = 0.6"},
    {"protocol":"sp = 0.8"},
], [
    ({"method":"R-KV"}, "1.25 0.75 0.5 0.5"),
    ({"method":"DuoAttention"}, "69.75 63.25 55.5 1.0"),
    ({"method":"KVZip"}, "71.25 67.25 53.0 0.25"),
    ({"method":"RLKV (Ours)"}, "68.5 68.25 58.25 3.0"),
],
    benchmark="LongReason",
    metric="Accuracy",
    unit="%",
    direction="higher",
    model="Qwen-3-4B-Thinking",
    notes="70K context length.")

coverage("Tables 1–2 include accuracy at the reported thresholds and all LongReason sparsities. Speed and window ablations are excluded.")
