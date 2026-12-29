# 2609.04526  Train on the Grid You Ship: Quantization-Aware Scale Training

table(6, "Table 1", [
    {"model":"Llama-3.1-8B","benchmark":"AG News","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.1-8B","benchmark":"Banking77","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.1-8B","benchmark":"CLINC150","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.1-8B","benchmark":"Spider","metric":"Execution accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-3.1-8B","benchmark":"FinQA","metric":"Numerical answer within 1% tolerance","unit":"%","direction":"higher"},
    {"model":"Qwen3-30B-A3B","benchmark":"AG News","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3-30B-A3B","benchmark":"Banking77","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3-30B-A3B","benchmark":"CLINC150","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3-30B-A3B","benchmark":"Spider","metric":"Execution accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3-30B-A3B","benchmark":"FinQA","metric":"Numerical answer within 1% tolerance","unit":"%","direction":"higher"},
], [
    ({"method":"Base (vendor)"}, "77.2 49.8 60.6 62.4 37.9 80.8 69.6 81.0 71.3 75.7"),
    ({"method":"Scale-QLoRA"}, "94.09 93.81 97.59 69.92 72.97 93.43 93.87 97.06 74.79 80.73"),
    ({"method":"QAT-LoRA, fixed scalar"}, "94.11 93.41 97.61 70.31 74.40 93.31 93.19 97.27 73.95 80.01"),
    ({"method":"PEQA-block + QAST"}, "94.05 93.57 97.67 70.12 74.16 93.91 92.27 97.05 72.47 78.64"),
    ({"method":"PEQA-row + QAST"}, "94.48 93.39 97.56 70.79 72.71 93.07 90.12 96.73 70.86 75.39"),
    ({"method":"Runtime QLoRA†"}, "93.90 92.82 97.63 69.89 74.66 93.78 93.02 97.14 74.63 80.47"),
    ({"method":"Naive + GPTQ merge"}, "92.62 91.06 96.98 70.60 67.83 93.45 92.75 96.45 75.24 79.69"),
    ({"method":"Naive + RTN merge"}, "80.18 54.73 67.39 61.96 41.67 82.50 70.13 82.27 70.63 76.90"),
],
    format="NVFP4",
    split="Full test sets",
    notes="Trained entries average seeds 0–2. Qwen PEQA-row FinQA retained the untrained base. Runtime QLoRA uses an unmerged adapter.")

table(6, "Table 2", [
    {"benchmark":"Banking77","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"FinQA","metric":"Numerical answer within 1% tolerance","unit":"%","direction":"higher"},
], [
    ({"method":"Nearest rounding"}, "68.38±1.01 57.63±5.33"),
    ({"method":"SR (9 draws)"}, "93.84±0.30 73.99±1.06"),
    ({"method":"lr 4×, nearest"}, "92.33±0.69 72.92±1.27"),
    ({"method":"+10% steps, nearest"}, "72.53±2.02 61.32±1.93"),
    ({"method":"+10% steps, QAST"}, "92.75±0.50 72.83±0.83"),
    ({"method":"QAST throughout"}, "93.81±0.44 72.97±1.66"),
],
    model="Llama-3.1-8B",
    format="NVFP4",
    protocol="Scale-QLoRA rank 58. Mean ± standard deviation over seeds 0–2.")

table(6, "Table 3", [
    {"method":"Base"},
    {"method":"Scale-QLoRA"},
    {"method":"QAT-LoRA"},
    {"method":"Naive LoRA","metric":"RTN merge accuracy change","direction":"higher","unit":"percentage points"},
], [
    ({"model":"gpt-oss-120B","benchmark":"Spider"}, "72.0 77.6 76.5 −3.1"),
    ({"model":"gpt-oss-120B","benchmark":"FinQA"}, "69.7 81.7 81.3 −1.0"),
    ({"model":"DeepSeek-V4","benchmark":"Banking77"}, "73.6 88.1 84.4 −2.3"),
    ({"model":"DeepSeek-V4","benchmark":"CLINC150"}, "86.6 96.5 95.4 −1.1"),
    ({"model":"DeepSeek-V4","benchmark":"Spider"}, "71.7 75.9 78.1 −2.4"),
    ({"model":"DeepSeek-V4","benchmark":"FinQA"}, "78.2 83.5 83.4 +0.1"),
],
    format="MXFP4",
    protocol="Seed 0",
    metric="Accuracy",
    direction="higher",
    unit="%")

table(7, "Table 4", [
    {"benchmark":"AG News","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Banking77","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"CLINC150","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Spider","metric":"Execution accuracy","unit":"%","direction":"higher"},
    {"benchmark":"FinQA","metric":"Numerical answer within 1% tolerance","unit":"%","direction":"higher"},
], [
    ({"method":"Scale-QLoRA (r6)"}, "90.3 90.5 96.4 74.2 68.5"),
    ({"method":"PEQA-block"}, "89.4 90.8 95.3 72.1 65.6"),
    ({"method":"PEQA-row"}, "89.7 86.7 95.2 73.4 65.5"),
    ({"method":"QAT-LoRA (fixed)"}, "89.6 89.5 95.0 72.3 61.6"),
    ({"method":"Runtime"}, "90.0 89.9 95.0 74.4 68.7"),
],
    model="gpt-oss-20b",
    format="MXFP4 experts",
    evaluator="vLLM 0.30",
    training="2000 examples, three-seed means")

table(7, "Table 5", [
    {"training":"Banking77"},
    {"training":"FinQA"},
    {"training":"Spider"},
], [
    ({"method":"Scale-QLoRA"}, "−0.3 21.3 3.2"),
    ({"method":"PEQA-block"}, "−0.9 14.7 4.4"),
    ({"method":"PEQA-row"}, "−0.1 6.6 1.2"),
    ({"method":"QAT-LoRA (fixed)"}, "0.6 29.4 5.0"),
    ({"method":"Runtime QLoRA"}, "−0.3 5.5 0.8"),
],
    model="Llama-3.1-8B",
    format="NVFP4",
    benchmark="MMLU, GSM8K and IFEval",
    metric="Mean drop vs. base",
    direction="lower",
    unit="points",
    protocol="Three seeds")

table(8, "Table 6", [
    {"method":"Scale-QLoRA","metric":"Accuracy","direction":"higher","unit":"%"},
    {"method":"SR without QAST","metric":"Accuracy difference vs. Scale-QLoRA","direction":"higher","unit":"points"},
    {"method":"RTN without QAST","metric":"Accuracy difference vs. Scale-QLoRA","direction":"higher","unit":"points"},
    {"method":"RTN without QAST","metric":"Importance ratios outside [0.8, 1.25]","direction":"lower","unit":"%"},
], [
    ({"benchmark":"MATH-500"}, "44.4 +0.2 −2.9 13.0"),
    ({"benchmark":"Spider"}, "75.2 −3.0 −6.7 53.5"),
    ({"benchmark":"FinQA"}, "74.0 −0.2 −11.5 29.9"),
],
    model="Llama-3.1-8B",
    format="NVFP4",
    protocol="GRPO, 4-bit rollouts, 100 steps, three seeds")

coverage("Tables 1–6 cover export, adaptation, forgetting and rollout comparisons. Training-state sizes, adapter-switch costs, timing and supplementary checks are excluded.")
