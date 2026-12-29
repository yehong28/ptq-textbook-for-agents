# 2608.13365  When Local Variance Optimality Is Not Enough:

table(6, "Table 1", [
    {"method":"Pairwise-only, default"},
    {"method":"Pairwise-only, K-only"},
    {"method":"Pairwise + Hadamard, default"},
    {"method":"Pairwise + Hadamard, K-only"},
], [
    ({"model":"Llama-3.2-1B"}, "+1.3339 +0.8053 −0.0099 +0.0461"),
    ({"model":"Llama-3.2-3B"}, "+0.4835 +0.3169 +0.0053 +0.0326"),
    ({"model":"Llama-3.1-8B"}, "+0.1898 +0.1238 −0.0002 +0.0127"),
    ({"model":"Mistral-7B-v0.3"}, "+0.0538 +0.0467 −0.0015 +0.0003"),
],
    weight_bits="4",
    activation_bits="4",
    kv_bits="4",
    format="Dynamic W4A4KV4",
    benchmark="WikiText-2",
    calibration="whip",
    protocol="Short context, n = 6",
    metric="Perplexity difference vs. full-head Hadamard",
    direction="lower")

table(6, "Table 2", [
    {"metric":"Mean perplexity","direction":"lower"},
    {"metric":"Perplexity difference vs. full-head Hadamard","direction":"lower"},
], [
    ({"method":"full-head Hadamard"}, "10.1121 N/A"),
    ({"method":"identity (no R3)"}, "10.5764 +0.4643[+0.4294,+0.4992]"),
    ({"method":"pairwise-only, ˆϕk"}, "10.5956 +0.4835[+0.4542,+0.5128]"),
    ({"method":"pairwise-only, ϕ∗k"}, "10.6499 +0.5378[+0.5071,+0.5686]"),
    ({"method":"pairwise + Hadamard, ˆϕk"}, "10.1174 +0.0053[−0.0026,+0.0132]"),
    ({"method":"pairwise + Hadamard, ϕ∗k"}, "10.1301 +0.0180[+0.0050,+0.0311]"),
],
    weight_bits="4",
    activation_bits="4",
    kv_bits="4",
    format="Dynamic W4A4KV4",
    benchmark="WikiText-2",
    calibration="whip",
    protocol="Short context, n = 6",
    model="Llama-3.2-3B",
    notes="Brackets give 90% confidence intervals for paired differences.")

table(8, "Table 3", [
    {"metric":"Mean K range"},
    {"metric":"Relative K quantization error","direction":"lower"},
    {"metric":"Perplexity difference vs. full-head Hadamard","direction":"lower"},
], [
    ({"method":"Block Hadamard, b = 2"}, "14.8156 0.02306 +0.4158[+0.3720,+0.4596]"),
    ({"method":"Block Hadamard, b = 4"}, "13.1189 0.01805 +0.2262[+0.2069,+0.2456]"),
    ({"method":"Block Hadamard, b = 8"}, "11.5768 0.01386 +0.1373[+0.1242,+0.1503]"),
    ({"method":"Block Hadamard, b = 16"}, "10.7337 0.01183 +0.0751[+0.0505,+0.0996]"),
    ({"method":"Block Hadamard, b = 32"}, "10.4475 0.01123 +0.0544[+0.0266,+0.0822]"),
    ({"method":"Block Hadamard, b = 64"}, "10.1357 0.01054 +0.0153[−0.0286,+0.0592]"),
    ({"method":"Block Hadamard, b = 128"}, "9.6431 0.00954 +0.0039[−0.0236,+0.0313]"),
    ({"method":"full-head Hadamard"}, "9.6420 0.00954 0"),
],
    weight_bits="4",
    activation_bits="4",
    kv_bits="4",
    format="Dynamic W4A4KV4",
    model="Llama-3.2-3B",
    benchmark="WikiText-2",
    protocol="Three paired seeds. Brackets give 90% confidence intervals.")

table(8, "Table 4", [
    {"metric":"Perplexity difference vs. full-head Hadamard","direction":"lower"},
], [
    ({"model":"Llama-3.2-3B","benchmark":"Proof-Pile","protocol":"Longest endpoint, 128K"}, "+0.193"),
    ({"model":"Llama-3.2-3B","benchmark":"PG19","protocol":"Longest endpoint, 128K"}, "+1.169"),
    ({"model":"Llama-3.2-1B","benchmark":"Proof-Pile","protocol":"Longest endpoint, 128K"}, "+0.513"),
    ({"model":"Llama-3.2-1B","benchmark":"PG19","protocol":"Longest endpoint, 128K"}, "+3.585"),
    ({"model":"Llama-3.1-8B","benchmark":"Proof-Pile","protocol":"Longest endpoint, 64K"}, "+0.074"),
    ({"model":"Llama-3.1-8B","benchmark":"PG19","protocol":"Longest endpoint, 64K"}, "+0.394"),
    ({"model":"Mistral-7B-v0.3","benchmark":"Proof-Pile","protocol":"Longest endpoint, 64K†"}, "+0.056"),
    ({"model":"Mistral-7B-v0.3","benchmark":"PG19","protocol":"Longest endpoint, 64K†"}, "+0.238"),
],
    weight_bits="4",
    activation_bits="4",
    kv_bits="4",
    format="Dynamic W4A4KV4",
    method="Pairwise-only, default estimator",
    notes="n = 3. Mistral endpoints are marked †.")

coverage("Tables 1–4 include paired differences, matched mean perplexities, mixing support and each longest context endpoint. The across-length ranges are excluded.")
