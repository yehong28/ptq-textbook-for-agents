# 2407.00088  T-MAC: CPU Renaissance via Table Lookup for

table(12, "Table 4", [
    {"benchmark":"End-to-end inference","metric":"Throughput","direction":"higher","unit":"tokens/s"},
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"lambada_openai","metric":"Perplexity","direction":"lower"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Un-quantized"}, "3.79 5.80 12.65 71.0"),
    ({"method":"llama.cpp","format":"4-bit"}, "5.65 5.96 12.95 70.8"),
    ({"method":"T-MAC","format":"4-bit"}, "7.34 5.96 12.95 70.8"),
    ({"method":"T-MAC (+FA)","format":"4-bit"}, "8.97 6.38 13.99 67.8"),
],
    model="Llama-2-7B",
    hardware="M2-Ultra, single thread")

table(12, "Table 5", [
    {"metric":"Throughput","direction":"higher","unit":"tokens/s"},
    {"metric":"Power","direction":"lower","unit":"W"},
    {"metric":"Energy","direction":"lower","unit":"J/token"},
], [
    ({"method":"llama.cpp (CPU)"}, "7.08 15.0 2.12"),
    ({"method":"llama.cpp (GPU)"}, "20.03 30.8 1.54"),
    ({"method":"T-MAC (CPU)"}, "15.62 10.4 0.66"),
],
    model="Llama-2-7B",
    format="2-bit",
    hardware="NVIDIA Jetson AGX Orin",
    benchmark="End-to-end inference")

coverage("Tables 4–5 include throughput, quality, power and energy results. Kernel error, specifications and the multi-device survey are excluded.")
