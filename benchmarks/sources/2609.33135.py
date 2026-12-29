# 2609.33135  MpFA: Hardware-Efficient Train-Free QK4V8

table(11, "Table 2", [
    {"model":"Llama-3.1-8B","method":"BF16"},
    {"model":"Llama-3.1-8B","method":"FP8"},
    {"model":"Llama-3.1-8B","method":"NVFP4+FP8"},
    {"model":"Llama-3.1-8B","method":"MpFA"},
    {"model":"Llama-3.1-8B","method":"MpFA","metric":"Loss recovered vs. NVFP4+FP8","direction":"higher","unit":"%"},
    {"model":"Qwen3-14B","method":"BF16"},
    {"model":"Qwen3-14B","method":"FP8"},
    {"model":"Qwen3-14B","method":"NVFP4+FP8"},
    {"model":"Qwen3-14B","method":"MpFA"},
    {"model":"Qwen3-14B","method":"MpFA","metric":"Loss recovered vs. NVFP4+FP8","direction":"higher","unit":"%"},
], [
    ({"benchmark":"MMLU"}, "0.685 0.683 0.644 0.674 73 0.787 0.787 0.776 0.785 82"),
    ({"benchmark":"HellaSwag"}, "0.785 0.785 0.765 0.780 75 0.774 0.774 0.768 0.773 83"),
    ({"benchmark":"WinoGrande"}, "0.752 0.751 0.735 0.745 59 0.727 0.726 0.712 0.720 53"),
    ({"benchmark":"GSM8K"}, "0.761 0.757 0.653 0.736 77 0.887 0.882 0.877 0.882 50"),
    ({"benchmark":"RULER-QA"}, "0.624 0.619 0.533 0.578 49 0.656 0.656 0.592 0.607 24"),
],
    metric="Accuracy",
    direction="higher")

coverage("Table 2 includes the BF16, FP8 and mixed FP4/FP8 controls, MpFA and its recovery percentages on both models. Parenthesized deltas and plotted timing are excluded.")
