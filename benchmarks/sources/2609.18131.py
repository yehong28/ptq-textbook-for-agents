# 2609.18131  Colla-Q: Toward Collaborative Experts in MoE Quantization

table(6, "Table 1", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Easy","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"16-bit reference","effective_bits":"16"}, "67.8 83.6 84.2 56.5 85.0 84.0 76.2 41.7 72.4"),
    ({"method":"Uniform","effective_bits":"2"}, "30.2 60.7 47.1 25.7 62.3 41.9 52.8 22.4 42.9"),
    ({"method":"OA-GPTQ","effective_bits":"2.54"}, "30.3 69.6 57.0 34.7 58.1 59.9 61.3 26.6 49.7"),
    ({"method":"BSP","effective_bits":"2.54"}, "25.1 62.8 49.4 29.8 53.8 51.5 56.0 23.9 44.0"),
    ({"method":"MxMoE","effective_bits":"2.54"}, "54.4 79.7 74.8 50.0 79.1 78.1 71.2 33.1 65.1"),
    ({"method":"PMQ","effective_bits":"2.54"}, "56.4 80.5 77.1 51.3 82.5 79.0 74.0 39.2 67.5"),
    ({"method":"Colla-Q","effective_bits":"2.54"}, "59.4 80.5 79.8 54.0 84.7 78.5 74.9 36.5 68.5"),
    ({"method":"MxMoE","effective_bits":"2.05"}, "42.3 75.4 68.6 41.5 71.4 71.7 66.8 29.9 58.4"),
    ({"method":"PMQ","effective_bits":"2.05"}, "46.8 79.2 73.1 48.4 80.6 75.0 71.3 31.8 63.3"),
    ({"method":"Colla-Q","effective_bits":"2.05"}, "52.9 77.8 74.9 46.4 83.3 72.4 72.0 32.3 64.0"),
    ({"method":"MxMoE","effective_bits":"1.57"}, "28.5 61.7 49.5 29.8 64.1 46.2 60.0 24.5 45.5"),
    ({"method":"PMQ","effective_bits":"1.57"}, "32.3 72.4 62.5 37.9 73.6 63.2 66.4 26.8 54.5"),
    ({"method":"Colla-Q","effective_bits":"1.57"}, "36.6 71.0 63.1 36.2 75.8 59.8 66.2 26.9 54.5"),
],
    model="Mixtral 8×7B")

table(6, "Table 2", [
    {"model":"DeepSeek-16B-Base","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"DeepSeek-16B-Base","benchmark":"Seven non-MMLU tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"DeepSeek-16B-Base","benchmark":"MMLU and non-MMLU mean","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Phi3.5-MoE","benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Phi3.5-MoE","benchmark":"Seven non-MMLU tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Phi3.5-MoE","benchmark":"MMLU and non-MMLU mean","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"16-bit reference","effective_bits":"16"}, "38.0 65.1 51.6 76.6 68.2 72.4"),
    ({"method":"OA-GPTQ","effective_bits":"2.54"}, "33.3 61.9 47.6 43.8 53.4 48.6"),
    ({"method":"BSP","effective_bits":"2.54"}, "29.7 56.7 43.2 39.4 44.9 42.2"),
    ({"method":"MxMoE","effective_bits":"2.54"}, "29.8 62.1 46.0 43.9 51.3 47.6"),
    ({"method":"PMQ","effective_bits":"2.54"}, "32.8 61.9 47.3 50.7 57.8 54.2"),
    ({"method":"Colla-Q","effective_bits":"2.54"}, "33.4 63.2 48.3 51.8 58.4 55.1"),
    ({"method":"MxMoE","effective_bits":"2.05"}, "26.4 57.8 42.1 27.8 42.3 35.1"),
    ({"method":"PMQ","effective_bits":"2.05"}, "27.0 58.0 42.5 25.4 50.5 38.0"),
    ({"method":"Colla-Q","effective_bits":"2.05"}, "27.1 59.2 43.1 28.3 52.9 40.6"),
    ({"method":"MxMoE","effective_bits":"1.57"}, "24.0 45.4 34.7 23.7 38.8 31.3"),
    ({"method":"PMQ","effective_bits":"1.57"}, "22.6 54.0 38.3 23.5 41.8 32.7"),
    ({"method":"Colla-Q","effective_bits":"1.57"}, "23.3 54.7 39.0 24.3 43.3 33.8"),
])

table(6, "Table 3", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"5"},
], [
    ({"method":"16-bit reference","effective_bits":"16"}, "70.6"),
    ({"method":"OA-GPTQ","effective_bits":"2.54"}, "58.1"),
    ({"method":"BSP","effective_bits":"2.54"}, "51.7"),
    ({"method":"MxMoE","effective_bits":"2.54"}, "59.1"),
    ({"method":"PMQ","effective_bits":"2.54"}, "61.2"),
    ({"method":"Colla-Q","effective_bits":"2.54"}, "62.5"),
],
    model="Mixtral 8×7B")

table(8, "Table 5", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Easy","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"PMQ","effective_bits":"2.54"}, "58.6 81.2 78.0 52.2 82.2 79.5 74.0 35.7 67.7"),
    ({"method":"Colla-Q","effective_bits":"2.54"}, "59.4 80.5 79.8 54.0 84.7 78.5 74.9 36.5 68.5"),
    ({"method":"PMQ","effective_bits":"2.05"}, "45.5 77.6 74.9 47.2 82.8 74.8 71.6 32.0 63.3"),
    ({"method":"Colla-Q","effective_bits":"2.05"}, "52.9 77.8 74.9 46.4 83.3 72.4 72.0 32.3 64.0"),
    ({"method":"PMQ","effective_bits":"1.57"}, "33.1 70.3 63.9 36.8 71.4 59.8 67.2 26.5 53.6"),
    ({"method":"Colla-Q","effective_bits":"1.57"}, "36.6 71.0 63.1 36.2 75.8 59.8 66.2 26.9 54.5"),
],
    model="Mixtral 8×7B",
    protocol="Minimax allocation, varying metric")

table(8, "Table 7", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Seven non-MMLU tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MMLU and non-MMLU mean","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"16-bit reference","effective_bits":"16"}, "67.8 73.0 70.4"),
    ({"method":"Quantization error","effective_bits":"2.54"}, "58.3 69.2 63.7"),
    ({"method":"Colla-Q","effective_bits":"2.54"}, "59.4 69.8 64.6"),
    ({"method":"Quantization error","effective_bits":"2.05"}, "49.9 65.8 57.8"),
    ({"method":"Colla-Q","effective_bits":"2.05"}, "52.9 65.6 59.3"),
    ({"method":"Quantization error","effective_bits":"1.57"}, "35.7 56.0 45.8"),
    ({"method":"Colla-Q","effective_bits":"1.57"}, "36.6 57.0 46.8"),
],
    model="Mixtral 8×7B",
    protocol="Error metric ablation")

table(8, "Table 6", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Easy","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"PMQ","effective_bits":"2.54"}, "57.6 79.5 78.4 51.9 83.5 78.8 72.4 36.4 67.3"),
    ({"method":"Colla-Q","effective_bits":"2.54"}, "59.4 80.5 79.8 54.0 84.7 78.5 74.9 36.5 68.5"),
    ({"method":"PMQ","effective_bits":"2.05"}, "49.3 77.4 72.7 45.2 81.7 73.3 71.5 33.9 63.1"),
    ({"method":"Colla-Q","effective_bits":"2.05"}, "52.9 77.8 74.9 46.4 83.3 72.4 72.0 32.3 64.0"),
    ({"method":"PMQ","effective_bits":"1.57"}, "34.2 72.1 59.1 36.2 72.3 61.3 63.4 27.2 53.2"),
    ({"method":"Colla-Q","effective_bits":"1.57"}, "36.6 71.0 63.1 36.2 75.8 59.8 66.2 26.9 54.5"),
],
    model="Mixtral 8×7B",
    protocol="Activation entropy metric, varying allocation algorithm")

table(8, "Table 8", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Seven non-MMLU tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MMLU and non-MMLU mean","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"16-bit reference","effective_bits":"16"}, "67.8 73 70.4"),
    ({"method":"Linear Layer","effective_bits":"2.54"}, "57.9 69.9 63.9"),
    ({"method":"Expert","effective_bits":"2.54"}, "59.4 69.8 64.6"),
    ({"method":"Linear Layer","effective_bits":"2.05"}, "49.1 65.1 57.1"),
    ({"method":"Expert","effective_bits":"2.05"}, "52.9 65.6 59.3"),
    ({"method":"Linear Layer","effective_bits":"1.57"}, "34.1 54.3 44.2"),
    ({"method":"Expert","effective_bits":"1.57"}, "36.6 57.0 46.8"),
],
    model="Mixtral 8×7B",
    protocol="Allocation granularity")

coverage("Tables 1–3 and 5–8 include all three models and reported budget settings. The two-term means are distinct from the eight-task means. Routing similarity and kernel timing are excluded.")
