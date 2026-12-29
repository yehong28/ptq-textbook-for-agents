# 2609.39223  QATFactory: A Versatile, Deployment-Aligned

table(13, "Table 2", [
    {"benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BigCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"benchmark":"UltraChat","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Pile","metric":"KL divergence","direction":"lower"},
    {"benchmark":"WikiText","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Three corpora","metric":"Mean KL divergence","direction":"lower"},
], [
    ({"method":"BF16 (reference)","model":"Qwen3.5 9B","format":"BF16"}, "84.3 72.8 87.4 90.3 74.0 50.7 82.3 31.7 71.7 — — — —"),
    ({"method":"RTN","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "77.8 72.1 84.4 89.3 70.0 40.7 63.7 25.0 65.4 0.0948 0.0566 0.0820 0.0778"),
    ({"method":"GPTQ","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "71.2 71.8 80.6 88.7 70.7 34.0 66.0 23.3 63.3 0.2121 0.0894 0.1181 0.1399"),
    ({"method":"QAD (trained with W4A16)","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "77.8 73.5 82.7 89.3 72.0 43.3 83.0 29.7 68.9 0.0852 0.0484 0.0710 0.0682"),
    ({"method":"QAD (trained with W4A4)","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "78.3 71.4 83.7 89.0 75.0 47.3 78.3 28.0 68.9 0.1008 0.0507 0.0723 0.0746"),
    ({"method":"RTN","model":"Qwen3.5 9B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "33.8 62.6 71.8 84.0 70.3 1.3 15.3 15.3 44.3 0.2303 0.1331 0.1742 0.1792"),
    ({"method":"GPTQ","model":"Qwen3.5 9B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "63.1 68.0 82.3 87.0 68.3 27.3 39.0 16.3 56.4 0.1800 0.1234 0.1670 0.1568"),
    ({"method":"QAD (trained with W4A16)","model":"Qwen3.5 9B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "66.7 68.7 79.2 86.7 71.3 28.7 47.7 13.3 57.8 0.1942 0.1109 0.1478 0.1510"),
    ({"method":"QAD (trained with W4A4)","model":"Qwen3.5 9B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "74.8 71.8 81.3 89.7 74.0 44.0 72.3 20.0 66.0 0.2031 0.0980 0.1303 0.1438"),
    ({"method":"BF16 (reference)","model":"DeepSeek R1 Distill Llama 8B","format":"BF16"}, "50.3 54.3 54.6 68.2 52.8 35.0 64.2 15.8 49.4 — — — —"),
    ({"method":"RTN","model":"DeepSeek R1 Distill Llama 8B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "45.3 48.9 52.3 67.7 53.5 30.8 57.9 13.2 46.2 0.1235 0.1596 0.1866 0.1566"),
    ({"method":"GPTQ","model":"DeepSeek R1 Distill Llama 8B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "45.7 49.8 50.6 68.6 52.8 32.0 57.4 14.3 46.4 0.1086 0.1335 0.1580 0.1334"),
    ({"method":"QAD (trained with W4A16)","model":"DeepSeek R1 Distill Llama 8B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "46.1 50.4 54.0 68.9 55.3 32.7 58.5 15.3 47.7 0.0855 0.1174 0.1311 0.1113"),
    ({"method":"QAD (trained with W4A4)","model":"DeepSeek R1 Distill Llama 8B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "43.9 48.3 53.4 68.2 54.5 32.0 57.8 15.0 46.6 0.0891 0.1197 0.1356 0.1148"),
    ({"method":"RTN","model":"DeepSeek R1 Distill Llama 8B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "39.8 42.2 46.1 62.9 54.1 26.0 50.2 12.8 41.8 0.2548 0.3535 0.3880 0.3321"),
    ({"method":"GPTQ","model":"DeepSeek R1 Distill Llama 8B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "40.1 45.2 46.1 62.9 52.4 26.3 49.7 12.2 41.9 0.2215 0.2910 0.3249 0.2791"),
    ({"method":"QAD (trained with W4A16)","model":"DeepSeek R1 Distill Llama 8B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "42.5 45.9 48.1 65.3 52.0 29.2 53.3 13.6 43.7 0.1787 0.2374 0.2754 0.2305"),
    ({"method":"QAD (trained with W4A4)","model":"DeepSeek R1 Distill Llama 8B","format":"MXFP4","weight_bits":"4","activation_bits":"4"}, "43.6 47.4 48.8 67.0 54.0 25.8 52.2 13.0 44.0 0.1601 0.2143 0.2525 0.2090"),
],
    notes="Deployment precision. QAD method labels distinguish W4A16 and W4A4 training.")

table(15, "Table 3", [
    {"benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BigCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Evaluated tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"benchmark":"UltraChat","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Pile","metric":"KL divergence","direction":"lower"},
    {"benchmark":"WikiText","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Three corpora","metric":"Mean KL divergence","direction":"lower"},
], [
    ({"method":"BF16 (reference)","model":"Qwen3-30B-A3B","format":"BF16"}, "62.12 73.33 39.00 93.00 66.86 — — — —"),
    ({"method":"RTN","model":"Qwen3-30B-A3B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "59.09 69.33 38.33 90.33 64.27 0.03813 0.02660 0.03624 0.03417"),
    ({"method":"QAD","model":"Qwen3-30B-A3B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "61.11 72.67 38.33 91.00 65.78 0.03381 0.02489 0.03545 0.03242"),
    ({"method":"FP8 (reference)","model":"MiniMax M2.7","format":"FP8"}, "78.8 78.0 22.0 88.7 66.9 — — — —"),
    ({"method":"RTN","model":"MiniMax M2.7","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "80.3 78.0 22.0 86.0 66.6 0.0517 0.0474 0.1033 0.0779"),
    ({"method":"QAD","model":"MiniMax M2.7","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "82.8 82.7 23.3 87.7 69.1 0.0454 0.0418 0.0930 0.0697"),
    ({"method":"BF16 (reference)","model":"Qwen3-8B","format":"BF16"}, "60.10 66.67 — — 63.39 — — — —"),
    ({"method":"MSE-optimal PTQ","model":"Qwen3-8B","format":"Q4_K"}, "56.06 62.67 — — 59.37 — — 0.0628 —"),
    ({"method":"QAD","model":"Qwen3-8B","format":"Q4_K"}, "59.09 63.33 — — 61.21 — — 0.0436 —"),
    ({"method":"BF16 (reference)","model":"Qwen3.5-9B","format":"BF16"}, "85.86 54.00 — — 69.93 — — — —"),
    ({"method":"MSE-optimal PTQ","model":"Qwen3.5-9B","format":"Q4_K"}, "77.27 38.00 — — 57.64 — — 0.0835 —"),
    ({"method":"QAD","model":"Qwen3.5-9B","format":"Q4_K"}, "79.80 49.33 — — 64.57 — — 0.0623 —"),
],
    notes="Dashes indicate unevaluated metrics. Q4_K uses llama.cpp.")

table(16, "Table 4", [
    {"method":"Full-param QAD"},
    {"method":"LoRA r=16"},
], [
    ({"metric":"Teacher weights (BF16)","direction":"lower","unit":"GiB"}, "16.68 0.00"),
    ({"metric":"Student weights, frozen (BF16)","direction":"lower","unit":"GiB"}, "3.79 16.68"),
    ({"metric":"Student weights, trainable (FP32)","direction":"lower","unit":"GiB"}, "25.77 0.16"),
    ({"metric":"Gradients (FP32)","direction":"lower","unit":"GiB"}, "25.77 0.16"),
    ({"metric":"Optimizer states (FP32)","direction":"lower","unit":"GiB"}, "51.55 0.32"),
    ({"metric":"Persistent subtotal","direction":"lower","unit":"GiB"}, "123.56 17.32"),
    ({"metric":"Activations","direction":"lower","unit":"GiB"}, "32.97 35.37"),
    ({"metric":"Temporary","direction":"lower","unit":"GiB"}, "10.00 4.50"),
    ({"metric":"GPU memory in use","direction":"lower","unit":"GiB"}, "166.53 57.19"),
],
    model="Qwen3.5 9B",
    benchmark="Training memory",
    protocol="8K sequence length")

table(17, "Table 5", [
    {"benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BigCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"benchmark":"UltraChat","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Pile","metric":"KL divergence","direction":"lower"},
    {"benchmark":"WikiText","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Three corpora","metric":"Mean KL divergence","direction":"lower"},
], [
    ({"method":"BF16 (reference)","model":"Qwen3.5 9B","format":"BF16"}, "84.3 72.8 87.4 90.3 74.0 50.7 82.3 31.7 71.7 — — — —"),
    ({"method":"Full QAD","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "77.8 73.5 82.7 89.3 72.0 43.3 83.0 29.7 68.9 0.0852 0.0484 0.0710 0.0682"),
    ({"method":"QAD + LoRA (r=4)","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "78.8 74.2 84.4 90.0 75.0 40.0 70.0 31.7 68.0 0.0831 0.0538 0.0797 0.0722"),
    ({"method":"QAD + LoRA (r=16)","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "77.8 72.8 83.3 90.7 70.3 45.3 73.0 29.3 67.8 0.0929 0.0520 0.0756 0.0735"),
    ({"method":"QAD + LoRA (r=64)","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "76.8 73.5 82.0 88.7 73.0 46.7 75.7 27.0 67.9 0.0885 0.0519 0.0738 0.0714"),
    ({"method":"QAD + LoRA (r=256)","model":"Qwen3.5 9B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "73.2 74.5 84.7 89.3 75.0 46.7 73.0 24.7 67.6 0.1056 0.0529 0.0747 0.0777"),
],
    protocol="LoRA rank comparison")

table(18, "Table 6", [
    {"benchmark":"GPQA-Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Pro","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BigCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Eight tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"benchmark":"UltraChat","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Pile","metric":"KL divergence","direction":"lower"},
    {"benchmark":"WikiText","metric":"KL divergence","direction":"lower"},
    {"benchmark":"Three corpora","metric":"Mean KL divergence","direction":"lower"},
], [
    ({"method":"BF16 (reference)","model":"Muse-Glimmer 30B","format":"BF16"}, "85.4 79.9 90.5 92.3 68.0 86.0 85.3 41.0 78.6 — — — —"),
    ({"method":"RTN","model":"Muse-Glimmer 30B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "79.3 79.9 89.1 93.0 63.7 84.7 86.3 38.7 76.8 0.0327 0.0235 0.0336 0.0299"),
    ({"method":"QAD + LoRA (r=32)","model":"Muse-Glimmer 30B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "82.8 79.9 90.5 93.7 67.7 86.7 86.3 39.3 78.4 0.0281 0.0205 0.0293 0.0260"),
    ({"method":"QAD + LoRA (r=64)","model":"Muse-Glimmer 30B","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "79.8 79.9 87.4 93.3 65.7 84.0 85.7 36.0 76.5 0.0286 0.0204 0.0295 0.0262"),
],
    protocol="LoRA rank comparison")

table(19, "Table 7", [
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"BigCodeBench","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench v6","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Three tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Teacher (reference)","training":"Teacher (reference)","format":"BF16"}, "54.67 30.67 86.33 57.22"),
    ({"method":"QAD","training":"Math-4K","format":"NVFP4","weight_bits":"4","activation_bits":"16"}, "47.33 28.67 79.00 51.67"),
    ({"method":"QAD","training":"Math-32K","format":"NVFP4","weight_bits":"4","activation_bits":"16"}, "51.33 30.00 81.67 54.33"),
    ({"method":"QAD","training":"Code-4K","format":"NVFP4","weight_bits":"4","activation_bits":"16"}, "46.67 30.67 79.67 52.34"),
    ({"method":"QAD","training":"Code-32K","format":"NVFP4","weight_bits":"4","activation_bits":"16"}, "52.00 34.00 82.67 56.22"),
    ({"method":"QAD","training":"Math-4K","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "42.00 25.33 72.00 46.44"),
    ({"method":"QAD","training":"Math-32K","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "44.00 23.67 74.67 47.45"),
    ({"method":"QAD","training":"Code-4K","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "45.33 26.33 77.67 49.78"),
    ({"method":"QAD","training":"Code-32K","format":"NVFP4","weight_bits":"4","activation_bits":"4"}, "46.67 24.33 78.33 49.78"),
],
    model="Qwen3.5 9B",
    protocol="32K generation budget, five samples per AIME25 problem and 300 problems per coding task.")

table(21, "Table 8", [
    {"benchmark":"AIME24","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Olympiad","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Qwen3-8B-Base (untrained)","format":"BF16","training":"—"}, "5.8 1.7 35.4 18.4 43.5 21.0"),
    ({"method":"BF16 RL","format":"BF16","training":"BF16"}, "20.0 17.1 82.5 49.0 91.9 52.1"),
    ({"method":"BF16 RL →RTN","format":"NVFP4","training":"BF16"}, "18.3 13.8 76.3 46.3 85.6 48.1"),
    ({"method":"QARL","format":"NVFP4","training":"NVFP4"}, "20.8 16.7 80.4 48.4 87.9 50.8"),
],
    model="Qwen3-8B-Base")

table(21, "Table 9", [
    {"metric":"Weight sync","direction":"lower","unit":"s"},
    {"metric":"vLLM rollout","direction":"lower","unit":"s"},
    {"metric":"Training forward","direction":"lower","unit":"s"},
    {"metric":"Backward","direction":"lower","unit":"s"},
    {"metric":"Total","direction":"lower","unit":"s"},
], [
    ({"method":"NVFP4 QARL"}, "0.99 28.31 1.52 3.14 33.96"),
    ({"method":"BF16 GRPO"}, "0.73 37.46 0.98 2.66 41.83"),
],
    model="Qwen3-8B-Base",
    benchmark="Time per optimizer step",
    notes="Backward includes activation-checkpoint recomputation.")

coverage("Tables 2–9 cover exported model scores and KL, memory, rank sensitivity, length and domain transfer, reasoning and RL timing. Format inventory, training curves and difference columns are excluded.")
