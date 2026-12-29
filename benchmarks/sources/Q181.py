# Q181  PsumQuant: In-line Post-training Partial Sum Quantizer for Energy Efficient NPU Inference

table(9, "Table 2", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"OpenBookQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"Llama 3.1 (8B)","method":"INT32 Psum"}, "80.6 79.2 74.1 55.0 45.8 66.9"),
    ({"model":"Llama 3.1 (8B)","method":"Static"}, "80.1 79.1 73.5 53.5 44.5 66.1"),
    ({"model":"Llama 3.1 (8B)","method":"PsumQuant"}, "80.5 79.0 73.4 54.0 45.0 66.4"),
    ({"model":"Phi-3 (3.8B)","method":"INT32 Psum"}, "80.8 77.0 73.1 58.2 46.6 67.1"),
    ({"model":"Phi-3 (3.8B)","method":"Static"}, "79.5 76.8 71.1 57.9 46.4 66.3"),
    ({"model":"Phi-3 (3.8B)","method":"PsumQuant"}, "80.5 77.0 71.2 57.7 46.6 66.6"),
    ({"model":"Qwen-2.5 (1.5B)","method":"INT32 Psum"}, "75.0 67.7 64.6 43.3 40.6 58.2"),
    ({"model":"Qwen-2.5 (1.5B)","method":"Static"}, "75.2 67.0 62.7 43.9 39.0 57.6"),
    ({"model":"Qwen-2.5 (1.5B)","method":"PsumQuant"}, "75.1 67.3 63.1 43.3 41.4 58.0"),
],
    shots="0",
    weight_bits="8",
    activation_bits="8",
    protocol="SmoothQuant, 128 × 128 systolic array",
    evaluator="LM Evaluation Harness")

table(9, "Table 3", [
    {"method":"INT32"},
    {"method":"Static"},
    {"method":"PsumQuant"},
], [
    ({"model":"ResNet-18"}, "71.12 67.66 70.04"),
    ({"model":"ResNet-34"}, "76.18 73.97 74.57"),
    ({"model":"Swin-T"}, "81.24 78.78 81.02"),
],
    benchmark="ImageNet",
    metric="Top-1 accuracy",
    unit="%",
    direction="higher",
    protocol="BPQ = 6, 128 × 128 array")

coverage("Tables 2–3 include all task accuracies and ImageNet results. The perplexity column lacks an explicit common corpus for all models. Improvement deltas, calibration times and appendix results are omitted.")
