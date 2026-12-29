# RNiZTqGvp7  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"benchmark":"MBPP","metric":"Accuracy","unit":"%","direction":"higher","calibration":"In-domain","model":"Qwen3-8B"},
    {"benchmark":"MBPP","metric":"Accuracy","unit":"%","direction":"higher","calibration":"In-domain","model":"Llama-3.1-8B-Instruct"},
    {"benchmark":"MBPP","metric":"Accuracy","unit":"%","direction":"higher","calibration":"In-domain","model":"Mistral-Small-3.2-24B-Instruct"},
    {"benchmark":"HumanEval","metric":"Accuracy","unit":"%","direction":"higher","calibration":"In-domain","model":"Qwen3-8B"},
    {"benchmark":"HumanEval","metric":"Accuracy","unit":"%","direction":"higher","calibration":"In-domain","model":"Llama-3.1-8B-Instruct"},
    {"benchmark":"HumanEval","metric":"Accuracy","unit":"%","direction":"higher","calibration":"In-domain","model":"Mistral-Small-3.2-24B-Instruct"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Qwen3-8B"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Llama-3.1-8B-Instruct"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Mistral-Small-3.2-24B-Instruct"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Qwen3-8B"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Llama-3.1-8B-Instruct"},
    {"benchmark":"MATH","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Mistral-Small-3.2-24B-Instruct"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Qwen3-8B"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Llama-3.1-8B-Instruct"},
    {"benchmark":"HotpotQA","metric":"Accuracy","unit":"%","direction":"higher","calibration":"Cross-task, DROP","model":"Mistral-Small-3.2-24B-Instruct"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","model":"Qwen3-8B"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","model":"Llama-3.1-8B-Instruct"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","model":"Mistral-Small-3.2-24B-Instruct"},
], [
    ({"method":"FP"}, "68.4 61.8 71.9 84.1 70.7 87.2 91.7 85.2 92.6 61.4 38.6 58.0 51.2 48.9 56.4 71.4 61.1 73.2"),
    ({"method":"GPTQ","weight_bits":"4","activation_bits":"8"}, "64.6 56.2 69.8 79.9 64.6 83.5 89.0 82.4 91.5 56.2 33.4 54.8 47.3 44.7 54.0 67.4 56.3 70.7"),
    ({"method":"OmniQuant","weight_bits":"4","activation_bits":"8"}, "65.3 58.3 69.3 79.3 65.9 84.8 89.9 82.1 91.2 57.6 35.2 55.4 48.7 46.3 54.6 68.2 57.6 71.1"),
    ({"method":"QuaRot","weight_bits":"4","activation_bits":"8"}, "66.0 57.1 70.3 80.5 67.7 84.1 90.6 83.2 92.0 57.0 34.0 55.8 49.3 45.6 55.0 68.7 57.5 71.4"),
    ({"method":"SERQ","weight_bits":"4","activation_bits":"8"}, "66.5 59.3 70.7 81.7 67.1 85.4 90.4 83.6 91.9 58.8 35.8 56.4 49.5 46.8 55.3 69.4 58.5 71.9"),
    ({"method":"Search → SERQ","weight_bits":"4","activation_bits":"8"}, "65.8 59.7 71.2 82.3 67.7 86.0 90.2 83.9 91.7 58.4 35.4 56.8 49.1 47.3 55.5 69.2 58.8 72.2"),
    ({"method":"SERQ → search","weight_bits":"4","activation_bits":"8"}, "67.0 60.2 70.5 81.1 68.3 85.4 90.9 83.5 92.1 59.2 36.6 56.6 49.8 46.9 55.8 69.6 59.1 72.1"),
    ({"method":"Q-RoR (ours)","weight_bits":"4","activation_bits":"8"}, "67.7 60.9 71.4 82.9 69.5 86.6 91.1 84.4 92.3 60.4 37.4 57.2 50.6 48.1 56.1 70.5 60.1 72.7"),
],
    protocol="Six-agent workflow with shared weights")

coverage("Table 1 includes the full-precision graph, all four PTQ baselines, both sequential search orders and joint adaptation. Other precisions and ablations are excluded.")
