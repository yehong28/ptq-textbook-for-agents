# 2408.13933  MobileQuant: Mobile-friendly Quantization for On-device Language

table(6, "Table 2", [
    {"model":"TinyLlaMA-1.1B","protocol":"Block-wise"},
    {"model":"TinyLlaMA-1.1B","protocol":"End-to-end"},
    {"model":"StableLM-2-1.6B","protocol":"Block-wise"},
    {"model":"StableLM-2-1.6B","protocol":"End-to-end"},
    {"model":"Gemma-2B","protocol":"Block-wise"},
    {"model":"Gemma-2B","protocol":"End-to-end"},
], [
    ({"method":"OmniQuant-Edge","calibration":"128 samples","training":"20 epochs"}, "18.3 19.9 35.4 40.4 23.0 32.5"),
    ({"method":"OmniQuant-Edge","calibration":"128 samples","training":"60 epochs"}, "18.3 17.4 37.0 36.5 23.7 26.1"),
    ({"method":"OmniQuant-Edge","calibration":"128 samples","training":"120 epochs"}, "18.1 17.1 37.1 35.1 24.0 23.1"),
    ({"method":"OmniQuant-Edge","calibration":"256 samples","training":"60 epochs"}, "17.9 17.1 35.9 34.2 24.5 22.0"),
    ({"method":"OmniQuant-Edge","calibration":"1024 samples","training":"60 epochs"}, "17.7 17.1 35.4 33.6 24.9 21.4"),
],
    weight_bits="4",
    activation_bits="8",
    benchmark="WikiText",
    metric="Perplexity",
    direction="lower")

table(6, "Table 3", [
    {"model":"TinyLlaMA-1.1B"},
    {"model":"StableLM-2-1.6B"},
    {"model":"Gemma-2B"},
], [
    ({"method":"FP16"}, "14.9 28.4 18.0"),
    ({"method":"OmniQuant-Edge","weight_bits":"8","activation_bits":"8"}, "16.3 30.9 23.4"),
    ({"method":"OmniQuant-Edge w ARL","weight_bits":"8","activation_bits":"8"}, "15.9 30.5 22.8"),
    ({"method":"OmniQuant-Edge","weight_bits":"4","activation_bits":"8"}, "18.8 36.0 23.9"),
    ({"method":"OmniQuant-Edge w ARL","weight_bits":"4","activation_bits":"8"}, "18.3 35.4 23.0"),
],
    benchmark="WikiText",
    metric="Perplexity",
    direction="lower")

table(7, "Table 4", [
    {"benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"TinyLlaMA-1.1B","method":"FP16","protocol":"FP16 reference in W8A8 block"}, "14.9 33 60 25"),
    ({"model":"TinyLlaMA-1.1B","method":"SmoothQuant-Edge","weight_bits":"8","activation_bits":"8"}, "27.1 29.6 52.8 24.9"),
    ({"model":"TinyLlaMA-1.1B","method":"OmniQuant-Edge","weight_bits":"8","activation_bits":"8"}, "16.3 31.7 58.4 24.9"),
    ({"model":"TinyLlaMA-1.1B","method":"MobileQuant","weight_bits":"8","activation_bits":"8"}, "15.5 31.9 59.2 25.0"),
    ({"model":"StableLM-2-1.6B","method":"FP16","protocol":"FP16 reference in W8A8 block"}, "28.4 39 65 32"),
    ({"model":"StableLM-2-1.6B","method":"SmoothQuant-Edge","weight_bits":"8","activation_bits":"8"}, "70.2 35.9 61.8 26.0"),
    ({"model":"StableLM-2-1.6B","method":"OmniQuant-Edge","weight_bits":"8","activation_bits":"8"}, "30.9 36.3 63.4 29.3"),
    ({"model":"StableLM-2-1.6B","method":"MobileQuant","weight_bits":"8","activation_bits":"8"}, "29.7 37.1 63.6 30.0"),
    ({"model":"Gemma-2B","method":"FP16","protocol":"FP16 reference in W8A8 block"}, "18.0 23 42 28"),
    ({"model":"Gemma-2B","method":"SmoothQuant-Edge","weight_bits":"8","activation_bits":"8"}, "45.3 23.0 39.0 25.8"),
    ({"model":"Gemma-2B","method":"OmniQuant-Edge","weight_bits":"8","activation_bits":"8"}, "23.4 22.4 39.9 26.8"),
    ({"model":"Gemma-2B","method":"MobileQuant","weight_bits":"8","activation_bits":"8"}, "20.3 21.8 40.9 25.8"),
    ({"model":"TinyLlaMA-1.1B","method":"FP16","protocol":"FP16 reference in W4A8 block"}, "14.9 33 60 25"),
    ({"model":"TinyLlaMA-1.1B","method":"OmniQuant-Edge","weight_bits":"4","activation_bits":"8"}, "18.8 28.8 56.4 25.5"),
    ({"model":"TinyLlaMA-1.1B","method":"MobileQuant","weight_bits":"4","activation_bits":"8"}, "17.1 32.3 57.0 25.5"),
    ({"model":"StableLM-2-1.6B","method":"FP16","protocol":"FP16 reference in W4A8 block"}, "28.4 39 65 32"),
    ({"model":"StableLM-2-1.6B","method":"OmniQuant-Edge","weight_bits":"4","activation_bits":"8"}, "36.0 34.9 60.2 25.9"),
    ({"model":"StableLM-2-1.6B","method":"MobileQuant","weight_bits":"4","activation_bits":"8"}, "33.6 35.6 60.5 24.1"),
    ({"model":"Gemma-2B","method":"FP16","protocol":"FP16 reference in W4A8 block"}, "18.0 23 42 28"),
    ({"model":"Gemma-2B","method":"OmniQuant-Edge","weight_bits":"4","activation_bits":"8"}, "23.9 23.1 38.1 25.5"),
    ({"model":"Gemma-2B","method":"MobileQuant","weight_bits":"4","activation_bits":"8"}, "21.4 23.0 38.9 25.6"),
],
    evaluator="Harness")

table(7, "Table 5", [
    {"benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Lambada","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16"}, "14.9 82.9"),
    ({"method":"W8A16"}, "15.2 82.9"),
    ({"method":"MobileQuant W8A8"}, "15.6 82.4"),
    ({"method":"full W8A8"}, "8e5 1.3"),
],
    model="TinyLLaMA-1.1B-Chat-v1.0",
    hardware="Snapdragon 8 Gen 3 HTP")

coverage("Tables 2–5 include range optimization, ARL, Harness and on-device scores. Parenthesized differences and efficiency panels are excluded.")
