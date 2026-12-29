# 8bCJW8E9CL  Under review as a conference paper at ICLR 2027

table(9, "Table 2", [
    {"benchmark":"MMLU-Pro"},
    {"benchmark":"GPQA-Diamond"},
    {"benchmark":"Math-L5"},
], [
    ({"model":"Nemotron-3-Nano-4B","method":"Conventional FP32 (reference)","metric":"Accuracy","direction":"higher","unit":"%"}, "67.2 56.7 89.5"),
    ({"model":"Nemotron-3-Super-120B-A12B-NVFP4","method":"Conventional FP32 (reference)","metric":"Accuracy","direction":"higher","unit":"%"}, "81.4 79.3 95.5"),
    ({"model":"Qwen3.5-4B","method":"Conventional FP32 (reference)","metric":"Accuracy","direction":"higher","unit":"%"}, "79.0 76.3 93.7"),
    ({"model":"Qwen3.5-122B-A10B-NVFP4","method":"Conventional FP32 (reference)","metric":"Accuracy","direction":"higher","unit":"%"}, "82.9 82.7 90.7"),
    ({"model":"Nemotron-3-Nano-4B","method":"Shared FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.3 −2.2 −1.1"),
    ({"model":"Nemotron-3-Super-120B-A12B-NVFP4","method":"Shared FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.3 −3.4 +0.2"),
    ({"model":"Qwen3.5-4B","method":"Shared FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.5 −1.5 −0.3"),
    ({"model":"Qwen3.5-122B-A10B-NVFP4","method":"Shared FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.1 −1.0 +1.2"),
    ({"model":"Nemotron-3-Nano-4B","method":"Shared FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.6 −1.0 −1.0"),
    ({"model":"Nemotron-3-Super-120B-A12B-NVFP4","method":"Shared FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.2 +0.0 +0.7"),
    ({"model":"Qwen3.5-4B","method":"Shared FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.4 −0.5 −0.5"),
    ({"model":"Qwen3.5-122B-A10B-NVFP4","method":"Shared FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.1 −2.7 +0.9"),
    ({"model":"Nemotron-3-Nano-4B","method":"Shared NVFP4+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−21.0 −31.3 −41.7"),
    ({"model":"Nemotron-3-Super-120B-A12B-NVFP4","method":"Shared NVFP4+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.9 −12.5 −2.9"),
    ({"model":"Qwen3.5-4B","method":"Shared NVFP4+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−1.1 −3.2 −1.7"),
    ({"model":"Qwen3.5-122B-A10B-NVFP4","method":"Shared NVFP4+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.5 −5.2 +2.5"),
    ({"model":"Nemotron-3-Nano-4B","method":"Separate FP8 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.6 −3.5 −0.6"),
    ({"model":"Nemotron-3-Super-120B-A12B-NVFP4","method":"Separate FP8 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.2 +0.2 +0.3"),
    ({"model":"Qwen3.5-4B","method":"Separate FP8 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.4 +2.4 −0.3"),
    ({"model":"Qwen3.5-122B-A10B-NVFP4","method":"Separate FP8 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.6 +0.0 +0.1"),
    ({"model":"Nemotron-3-Nano-4B","method":"Separate NVFP4 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−1.7 −6.7 −1.5"),
    ({"model":"Nemotron-3-Super-120B-A12B-NVFP4","method":"Separate NVFP4 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.5 −1.4 −0.1"),
    ({"model":"Qwen3.5-4B","method":"Separate NVFP4 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.2 +0.7 −0.1"),
    ({"model":"Qwen3.5-122B-A10B-NVFP4","method":"Separate NVFP4 / FP16+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.8 −2.0 +1.3"),
    ({"model":"Nemotron-3-Nano-4B","method":"Separate NVFP4 / FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−2.1 −5.6 −2.8"),
    ({"model":"Nemotron-3-Super-120B-A12B-NVFP4","method":"Separate NVFP4 / FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.2 −1.4 +0.1"),
    ({"model":"Qwen3.5-4B","method":"Separate NVFP4 / FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "−0.6 +1.5 −0.3"),
    ({"model":"Qwen3.5-122B-A10B-NVFP4","method":"Separate NVFP4 / FP8+SR","metric":"Accuracy change vs FP32","direction":"higher","unit":"percentage points"}, "+0.8 −1.7 +1.5"),
])

coverage("Table 2 includes FP32 accuracy and signed changes for each model and task. Per-model entries follow the caption order. Cross-model means and timing plots are excluded.")
