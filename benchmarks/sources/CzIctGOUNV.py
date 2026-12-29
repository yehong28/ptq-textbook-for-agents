# CzIctGOUNV  Under review as a conference paper at ICLR 2027

table(9, "Table 3", [
    {"benchmark":"PICO","metric":"Memory reduction","direction":"higher","unit":"%","model":"Qwen3-14B"},
    {"benchmark":"PICO","metric":"Memory reduction","direction":"higher","unit":"%","model":"Qwen3-32B"},
    {"benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"Qwen3-14B"},
    {"benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0","model":"Qwen3-32B"},
], [
    ({"method":"Dense, reference"}, "– – 68.40 68.21"),
    ({"method":"INT4 (GPTQ)","protocol":"RIA 50%"}, "12.21 12.33 64.97 66.15"),
    ({"method":"INT4 (AWQ)","protocol":"RIA 50%"}, "12.18 12.30 64.95 65.81"),
    ({"method":"FP8 (E4M3)","protocol":"RIA 50%"}, "11.64 11.72 65.49 66.38"),
    ({"method":"NVFP4","protocol":"RIA 50%"}, "12.05 12.16 64.65 67.07"),
    ({"method":"MXFP4","protocol":"RIA 50%"}, "12.02 12.11 64.94 67.17"),
    ({"method":"INT4 (GPTQ)","protocol":"Wanda 50%"}, "12.09 12.43 66.19 66.31"),
    ({"method":"INT4 (AWQ)","protocol":"Wanda 50%"}, "12.25 12.36 65.65 66.37"),
    ({"method":"FP8 (E4M3)","protocol":"Wanda 50%"}, "11.70 11.79 66.73 66.84"),
    ({"method":"NVFP4","protocol":"Wanda 50%"}, "12.11 12.22 65.44 66.62"),
    ({"method":"MXFP4","protocol":"Wanda 50%"}, "12.08 12.19 65.46 66.88"),
    ({"method":"INT4 (GPTQ)","protocol":"ALPS 50%"}, "12.34 12.45 66.19 67.74"),
    ({"method":"INT4 (AWQ)","protocol":"ALPS 50%"}, "12.31 12.42 66.25 66.70"),
    ({"method":"FP8 (E4M3)","protocol":"ALPS 50%"}, "11.75 11.83 66.26 68.15"),
    ({"method":"NVFP4","protocol":"ALPS 50%"}, "12.17 12.27 66.09 67.62"),
    ({"method":"MXFP4","protocol":"ALPS 50%"}, "12.13 12.24 65.98 67.53"),
    ({"method":"SpinQuant W3","protocol":"ALPS 50%"}, "– – 64.93 65.45"),
    ({"method":"SpinQuant W3 + LoRA","protocol":"ALPS 50%"}, "11.86 11.97 65.36 66.69"),
    ({"method":"INT4 (GPTQ)","protocol":"Wanda 60%"}, "22.28 22.25 60.54 63.12"),
    ({"method":"INT4 (GPTQ) + LoRA","protocol":"Wanda 60%"}, "22.29 22.26 66.07 65.79"),
],
    notes="PICO is lossless. Zero-shot averages are set by the underlying pruning and quantization pipeline.")

coverage("Table 3 includes both Qwen3 sizes, dense references, pruning and quantization variants, and reported LoRA combinations. Per-task appendix and other analyses are excluded.")
