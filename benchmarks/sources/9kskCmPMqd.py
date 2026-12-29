# 9kskCmPMqd  Under review as a conference paper at ICLR 2027

table(4, "Table 1", [
    {"benchmark":"Seven-benchmark aggregate"},
    {"benchmark":"Hard subset (GPQA Diamond, MATH500 and GSM8K)"},
], [
    ({"model":"Qwen2.5-7B","method":"BF16","notes":"Terms 105/105, 95% interval vs BF16 reference"}, "8.7 14.6"),
    ({"model":"Qwen2.5-7B","method":"GPTQ W8A16","notes":"Terms 105/105, 95% interval vs BF16 [−1.00, +0.52]"}, "8.4 14.0"),
    ({"model":"Qwen2.5-7B","method":"GPTQ W4A16","notes":"Terms 105/105, 95% interval vs BF16 [−0.16, +1.46]"}, "9.5 15.7"),
    ({"model":"Qwen2.5-7B","method":"FP8 W8A8","notes":"Terms 105/105, 95% interval vs BF16 [+7.69, +9.40]"}, "17.2 24.0"),
    ({"model":"Llama-3.1-8B","method":"BF16","notes":"Terms 105/105, 95% interval vs BF16 reference"}, "13.9 21.1"),
    ({"model":"Llama-3.1-8B","method":"GPTQ W8A16","notes":"Terms 100/105, 95% interval vs BF16 [−0.81, +0.94]"}, "14.5 21.4"),
    ({"model":"Llama-3.1-8B","method":"FP8 W8A8","notes":"Terms 88/105, 95% interval vs BF16 [+7.63, +9.60]"}, "25.3 32.6"),
    ({"model":"Llama-3.1-8B","method":"BF16 with FP8 KV","notes":"Terms 105/105, 95% interval vs BF16 [+3.27, +5.09]"}, "18.2 26.8"),
],
    metric="Answer disagreement",
    direction="lower",
    unit="%")

coverage("Table 1 includes all published quantization regimes and both slices. The paper excludes two parse-degenerate regimes. Exact sequence matches, extensions and throughput tables are omitted.")
