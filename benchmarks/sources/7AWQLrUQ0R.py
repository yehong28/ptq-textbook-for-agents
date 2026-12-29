# 7AWQLrUQ0R  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"model":"Granite-4.0-H-350M","benchmark":"MedQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Granite-4.0-H-350M","benchmark":"TAT-QA","metric":"F1","direction":"higher"},
    {"model":"Granite-4.0-H-350M","benchmark":"QASPER","metric":"Answer F1","direction":"higher"},
    {"model":"Qwen3.5-0.8B","benchmark":"MedQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Qwen3.5-0.8B","benchmark":"TAT-QA","metric":"F1","direction":"higher"},
    {"model":"Qwen3.5-0.8B","benchmark":"QASPER","metric":"Answer F1","direction":"higher"},
], [
    ({"method":"QA-LoRA","format":"4-bit"}, "26.787 16.715 16.844 37.078 41.027 12.464"),
    ({"method":"QBLoRA","format":"4-bit"}, "25.137 27.746 16.218 40.613 49.481 17.511"),
    ({"method":"GPTQ+LoRA","format":"4-bit"}, "30.715 42.413 18.797 45.719 63.432 22.976"),
    ({"method":"GPTQ-intrinsic","format":"4-bit"}, "33.386 44.395 22.772 45.090 63.289 23.179"),
    ({"method":"TAQI (ours)","format":"4-bit"}, "34.093 45.721 23.217 42.105 63.957 23.945"),
    ({"method":"QA-LoRA","format":"3-bit"}, "26.002 9.316 14.608 28.751 34.648 6.930"),
    ({"method":"QBLoRA","format":"3-bit"}, "27.101 20.542 11.946 31.658 43.764 17.251"),
    ({"method":"GPTQ+LoRA","format":"3-bit"}, "27.808 38.633 19.127 35.428 59.233 21.063"),
    ({"method":"GPTQ-intrinsic","format":"3-bit"}, "29.851 41.430 22.588 36.371 59.130 21.305"),
    ({"method":"TAQI (ours)","format":"3-bit"}, "29.694 42.155 22.632 37.863 60.618 23.865"),
    ({"method":"QA-LoRA","format":"2-bit"}, "21.524 0.048 2.174 25.295 0.265 1.301"),
    ({"method":"QBLoRA","format":"2-bit"}, "25.216 0.117 1.835 23.488 0.676 0.923"),
    ({"method":"GPTQ+LoRA","format":"2-bit"}, "24.823 21.056 15.320 24.352 34.737 8.323"),
    ({"method":"GPTQ-intrinsic","format":"2-bit"}, "26.551 31.124 18.418 24.038 29.081 4.494"),
    ({"method":"TAQI (ours)","format":"2-bit"}, "26.316 33.278 21.695 27.730 48.190 21.457"),
])

coverage("Table 1 includes both backbones, all three primary metrics and all bit settings. Relative differences, ablations and appendix diagnostics are excluded.")
