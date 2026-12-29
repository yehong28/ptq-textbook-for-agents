# 2405.06001  LLMC: Benchmarking Large Language Model Quantization with a

table(3, "Table 1", [
    {"weight_bits":"3","activation_bits":"16","group_size":"128","method":"GPTQ"},
    {"weight_bits":"3","activation_bits":"16","group_size":"128","method":"AWQ"},
    {"weight_bits":"6","activation_bits":"6","method":"OmniQuant"},
], [
    ({"calibration":"C4"}, "6.323 6.173 5.717"),
    ({"calibration":"Pile (val)"}, "6.330 6.195 5.753"),
    ({"calibration":"WikiText2"}, "6.133 6.144 5.697"),
],
    model="LLaMA-2-7B",
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower",
    split="test")

table(5, "Table 4", [
    {"model":"LLaMA-2-7B","benchmark":"WikiText2 and C4","metric":"Average perplexity","direction":"lower"},
    {"model":"LLaMA-2-7B","benchmark":"Reported task average","metric":"Average accuracy","unit":"%","direction":"higher"},
    {"model":"LLaMA-2-70B","benchmark":"WikiText2 and C4","metric":"Average perplexity","direction":"lower"},
    {"model":"LLaMA-2-70B","benchmark":"Reported task average","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"w3a16g128 AWQ","weight_bits":"3","activation_bits":"16","group_size":"128"}, "7.25 61.18 4.90 80.95"),
    ({"method":"AWQ w/ asym. clip","weight_bits":"3","activation_bits":"16","group_size":"128"}, "7.21 61.59 4.89 81.07"),
    ({"method":"w2a16g64 AWQ","weight_bits":"2","activation_bits":"16","group_size":"64"}, "1.8e5 37.69 6.8e4 32.84"),
    ({"method":"AWQ w/ asym. clip","weight_bits":"2","activation_bits":"16","group_size":"64"}, "13.26 48.77 6.49 75.31"),
])

table(6, "Table 6", [
    {"method":"GPTQ"},
    {"method":"AWQ"},
    {"method":"AWQ w/ GPTQ"},
    {"method":"QuaRot"},
    {"method":"QuaRot w/ GPTQ"},
], [
    ({"benchmark":"WikiText2 and C4","metric":"Average perplexity","direction":"lower"}, "10.67 10.98 10.55 50.00 10.35"),
    ({"benchmark":"Reported task average","metric":"Average accuracy","unit":"%","direction":"higher"}, "71.96 70.72 72.72 45.90 74.84"),
],
    model="LLaMA-3-8B",
    weight_bits="3",
    activation_bits="16",
    group_size="128")

coverage("Tables 1, 4 and 6 include calibration, clipping and reconstruction comparisons. Shuffling deltas, shaded diagnostic panels and other models are omitted.")
