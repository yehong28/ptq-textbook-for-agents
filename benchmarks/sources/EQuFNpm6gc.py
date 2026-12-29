# EQuFNpm6gc  Under review as a conference paper at ICLR 2027

table(9, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Nine downstream tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"Dense FP16","model":"LLaMA-3 8B"}, "6.14 9.44 65.91"),
    ({"method":"ThinQuant","model":"LLaMA-3 8B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "7.91 12.83 59.70"),
    ({"method":"DartQuant","model":"LLaMA-3 8B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "8.22 13.37 59.00"),
    ({"method":"SpinQuant","model":"LLaMA-3 8B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "7.67 12.69 59.62"),
    ({"method":"Dense FP16","model":"LLaMA-3 70B"}, "2.86 7.17 72.70"),
    ({"method":"ThinQuant","model":"LLaMA-3 70B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.63 10.34 65.83"),
    ({"method":"DartQuant","model":"LLaMA-3 70B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "7.55 15.69 58.64"),
    ({"method":"SpinQuant","model":"LLaMA-3 70B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.05 9.71 67.87"),
    ({"method":"Dense FP16","model":"LLaMA-2 7B"}, "5.47 7.26 61.16"),
    ({"method":"ThinQuant","model":"LLaMA-2 7B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "6.18 8.41 57.28"),
    ({"method":"DartQuant","model":"LLaMA-2 7B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "6.33 8.63 56.39"),
    ({"method":"SpinQuant","model":"LLaMA-2 7B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "6.12 8.49 56.98"),
    ({"method":"Dense FP16","model":"LLaMA-2 13B"}, "4.88 6.73 64.30"),
    ({"method":"ThinQuant","model":"LLaMA-2 13B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.47 7.67 61.10"),
    ({"method":"DartQuant","model":"LLaMA-2 13B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.51 7.71 61.35"),
    ({"method":"SpinQuant","model":"LLaMA-2 13B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.35 7.61 61.73"),
    ({"method":"Dense FP16","model":"LLaMA-2 70B"}, "3.32 5.71 69.52"),
    ({"method":"ThinQuant","model":"LLaMA-2 70B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "3.91 6.24 66.92"),
    ({"method":"DartQuant","model":"LLaMA-2 70B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "3.91 6.22 67.18"),
    ({"method":"SpinQuant","model":"LLaMA-2 70B","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "3.85 6.19 67.62"),
])

table(9, "Table 2", [
    {"model":"LLaMA-3 70B"},
    {"model":"LLaMA-3.1 405B"},
], [
    ({"method":"Dense FP16"}, "2.86 1.44"),
    ({"method":"GPTQ + QuaRot"}, "6.04 5.82"),
    ({"method":"GPTAQ + QuaRot"}, "5.81 3.48"),
    ({"method":"GPTQ + ThinQuant"}, "5.63 3.10"),
    ({"method":"GPTAQ + ThinQuant"}, "5.46 2.97"),
],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    notes="Compressed 70B runs use W4A4KV4. Compressed 405B runs use W4A4.")

coverage("Tables 1 and 2 include dense and quantized quality metrics. Runtime, calibration memory and supplemental studies are omitted.")
