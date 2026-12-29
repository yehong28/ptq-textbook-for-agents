# 8LqHKWRyvw  Under review as a conference paper at ICLR 2027

table(6, "Table 2", [
    {"metric":"Time to first token","direction":"lower","unit":"s"},
    {"metric":"Reserved memory","direction":"lower","unit":"GiB"},
    {"metric":"Prefill throughput","direction":"higher","unit":"tokens/s"},
    {"benchmark":"LongBench v2","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16"}, "4.247 21.20 7,716.2 35.55"),
    ({"method":"FP4 (SageAttention3)"}, "3.665 21.20 8,941.0 31.89"),
    ({"method":"ThriftAttention @ 5%"}, "3.685 21.65 8,892.3 34.89"),
    ({"method":"SpargeAttention @25%"}, "3.706 21.32 8,841.6 29.57"),
    ({"method":"FlexPrefill (γ = 0.95)"}, "3.194 22.03 10,260.8 32.23"),
    ({"method":"MInference"}, "5.384 21.20 6,086.0 34.55"),
],
    model="Ministral-3-8b",
    hardware="RTX Pro 6000",
    benchmark="End-to-end inference")

table(6, "Table 3", [
    {"metric":"Time between tokens","direction":"lower","unit":"ms"},
    {"metric":"Decode throughput","direction":"higher","unit":"tokens/s"},
    {"metric":"Resident memory","direction":"lower","unit":"GiB"},
    {"benchmark":"LongBench v2","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16"}, "15.74 63.55 20.21 35.55"),
    ({"method":"FP4 (SageAttention3)"}, "12.70 78.75 21.43 31.89"),
    ({"method":"ThriftAttention @ 5%"}, "13.02 76.80 25.78 34.89"),
    ({"method":"QUEST @28.75%"}, "13.66 73.21 20.49 33.55"),
    ({"method":"RocketKV @1024"}, "17.42 57.40 16.96 29.90"),
    ({"method":"SnapKV @1024"}, "13.18 75.90 16.56 31.56"),
],
    model="Ministral-3-8b",
    hardware="RTX Pro 6000",
    benchmark="End-to-end inference")

table(8, "Table 5", [
    {"protocol":"Length 8k"},
    {"protocol":"Length 16k"},
    {"protocol":"Length 32k"},
    {"protocol":"Length 65k"},
    {"protocol":"Length 131k"},
], [
    ({"model":"Llama3.1 (8B)","method":"FP16"}, "0.274 0.337 0.341 0.329 0.279"),
    ({"model":"Llama3.1 (8B)","method":"FP4 (SageAttention3)"}, "0.138 0.161 0.149 0.127 0.088"),
    ({"model":"Llama3.1 (8B)","method":"ThriftAttention @ 5%"}, "0.265 0.331 0.312 0.310 0.216"),
    ({"model":"Llama3.1 (8B)","method":"ThriftAttention @ 10%"}, "0.261 0.334 0.318 0.303 0.211"),
    ({"model":"Llama3.1 (8B)","method":"ThriftAttention @ 25%"}, "0.262 0.343 0.323 0.312 0.217"),
    ({"model":"Qwen3 (4B)","method":"FP16"}, "0.321 0.270 0.280 0.222 0.154"),
    ({"model":"Qwen3 (4B)","method":"FP4 (SageAttention3)"}, "0.175 0.156 0.162 0.084 0.073"),
    ({"model":"Qwen3 (4B)","method":"ThriftAttention @ 5%"}, "0.303 0.252 0.279 0.195 0.130"),
    ({"model":"Qwen3 (4B)","method":"ThriftAttention @ 10%"}, "0.312 0.260 0.278 0.202 0.135"),
    ({"model":"Qwen3 (4B)","method":"ThriftAttention @ 25%"}, "0.318 0.268 0.275 0.222 0.148"),
    ({"model":"Qwen3 (8B)","method":"FP16"}, "0.277 0.301 0.272 0.232 0.214"),
    ({"model":"Qwen3 (8B)","method":"FP4 (SageAttention3)"}, "0.143 0.139 0.154 0.103 0.096"),
    ({"model":"Qwen3 (8B)","method":"ThriftAttention @ 5%"}, "0.275 0.294 0.271 0.198 0.192"),
    ({"model":"Qwen3 (8B)","method":"ThriftAttention @ 10%"}, "0.268 0.298 0.271 0.216 0.209"),
    ({"model":"Qwen3 (8B)","method":"ThriftAttention @ 25%"}, "0.264 0.298 0.273 0.217 0.210"),
    ({"model":"Ministral 3 (8B)","method":"FP16"}, "0.325 0.318 0.343 0.338 0.326"),
    ({"model":"Ministral 3 (8B)","method":"FP4 (SageAttention3)"}, "0.141 0.155 0.169 0.174 0.157"),
    ({"model":"Ministral 3 (8B)","method":"ThriftAttention @ 5%"}, "0.323 0.318 0.347 0.327 0.331"),
    ({"model":"Ministral 3 (8B)","method":"ThriftAttention @ 10%"}, "0.328 0.318 0.337 0.334 0.338"),
    ({"model":"Ministral 3 (8B)","method":"ThriftAttention @ 25%"}, "0.323 0.318 0.344 0.331 0.334"),
],
    benchmark="HELMET",
    metric="Score",
    direction="higher")

coverage("Tables 2, 3 and 5 include prefill, decoding and per-length HELMET results. Kernel, budget and likelihood diagnostics remain outside this extraction.")
