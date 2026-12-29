# 2610.20353  Beyond Expert Rankings: Contrast Calibration for Mixed-Precision MoE

table(6, "Table 1", [
    {"mixed_precision":"2.0 routed bpw","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"mixed_precision":"2.0 routed bpw","metric":"Native-to-quantized KL divergence","direction":"lower"},
    {"mixed_precision":"2.0 routed bpw","metric":"Native top-token agreement","direction":"higher","unit":"%"},
    {"mixed_precision":"2.5 routed bpw","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"mixed_precision":"2.5 routed bpw","metric":"Native-to-quantized KL divergence","direction":"lower"},
    {"mixed_precision":"2.5 routed bpw","metric":"Native top-token agreement","direction":"higher","unit":"%"},
    {"mixed_precision":"3.0 routed bpw","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"mixed_precision":"3.0 routed bpw","metric":"Native-to-quantized KL divergence","direction":"lower"},
    {"mixed_precision":"3.0 routed bpw","metric":"Native top-token agreement","direction":"higher","unit":"%"},
], [
    ({"model":"Qwen3.6-35B-A3B","method":"MxMoE (Duanmu et al., 2025)"}, "8.0690 0.2727 79.87 7.2930 0.1489 85.30 7.0630 0.0870 88.93"),
    ({"model":"Qwen3.6-35B-A3B","method":"FRI-MxMoE (Qi et al., 2026)"}, "8.4293 0.3118 78.14 7.9069 0.2359 80.90 7.6321 0.1992 82.55"),
    ({"model":"Qwen3.6-35B-A3B","method":"AlphaQ (Yang et al., 2026)"}, "7.7790 0.2047 81.76 7.3119 0.1236 85.70 6.9932 0.0671 89.49"),
    ({"model":"Qwen3.6-35B-A3B","method":"MODE (Chen et al., 2026)"}, "8.4724 0.3291 78.30 7.6407 0.1901 83.68 7.2792 0.1196 87.21"),
    ({"model":"Qwen3.6-35B-A3B","method":"GEMQ (alloc.) (Deng et al., 2026)"}, "7.9142 0.2189 81.89 7.3333 0.1160 87.01 7.1582 0.0762 89.85"),
    ({"model":"Qwen3.6-35B-A3B","method":"NatScale (ours)"}, "7.6767 0.1988 82.98 7.1507 0.0984 87.94 7.0149 0.0575 90.72"),
    ({"model":"Qwen3.8-Flash-Next","method":"MxMoE (Duanmu et al., 2025)"}, "6.1777 0.5873 73.14 5.3389 0.4109 78.66 4.9619 0.2765 82.69"),
    ({"model":"Qwen3.8-Flash-Next","method":"FRI-MxMoE (Qi et al., 2026)"}, "5.5050 0.4766 75.78 5.2422 0.4055 77.79 5.1490 0.3607 79.04"),
    ({"model":"Qwen3.8-Flash-Next","method":"AlphaQ (Yang et al., 2026)"}, "5.1147 0.3445 79.42 4.7987 0.2487 82.82 4.8261 0.1381 86.72"),
    ({"model":"Qwen3.8-Flash-Next","method":"MODE (Chen et al., 2026)"}, "5.5368 0.4446 76.93 4.9840 0.2594 82.48 4.7954 0.1663 86.04"),
    ({"model":"Qwen3.8-Flash-Next","method":"GEMQ (alloc.) (Deng et al., 2026)"}, "6.0587 0.5370 73.64 5.2986 0.3382 79.56 4.9891 0.2243 83.50"),
    ({"model":"Qwen3.8-Flash-Next","method":"NatScale (ours)"}, "5.0678 0.3293 80.22 4.8344 0.1941 84.86 4.7430 0.1243 87.67"),
    ({"model":"DeepSeek-V4-Flash-0731","method":"MxMoE (Duanmu et al., 2025)"}, "21.1285 1.6657 58.43 16.4595 1.3704 62.85 9.8755 0.8292 71.11"),
    ({"model":"DeepSeek-V4-Flash-0731","method":"FRI-MxMoE (Qi et al., 2026)"}, "12.5689 1.1318 65.65 9.7246 0.8756 69.59 7.4664 0.6025 74.56"),
    ({"model":"DeepSeek-V4-Flash-0731","method":"AlphaQ (Yang et al., 2026)"}, "9.0467 0.7834 71.61 6.3970 0.4146 79.38 5.6550 0.2259 84.88"),
    ({"model":"DeepSeek-V4-Flash-0731","method":"MODE (Chen et al., 2026)"}, "15.2631 1.3185 63.07 9.1905 0.7947 71.26 6.4961 0.4273 78.63"),
    ({"model":"DeepSeek-V4-Flash-0731","method":"GEMQ (alloc.) (Deng et al., 2026)"}, "8.9568 0.8201 70.05 6.1106 0.3652 81.01 5.5451 0.2103 85.98"),
    ({"model":"DeepSeek-V4-Flash-0731","method":"NatScale (ours)"}, "8.3647 0.7293 72.15 5.9615 0.3361 81.57 5.4883 0.1936 86.16"),
],
    benchmark="WikiText-2",
    notes="Nominal routed-weight budgets. NatScale uses a fixed contrast target of one nat.")

table(8, "Table 2", [
    {"protocol":"UD reference tier IQ1_M","metric":"Total size","direction":"lower","unit":"GB"},
    {"protocol":"UD reference tier IQ1_M","metric":"Native-to-quantized KL divergence","direction":"lower"},
    {"protocol":"UD reference tier IQ1_M","metric":"Native top-token agreement","direction":"higher","unit":"%"},
    {"protocol":"UD reference tier Q2_K_XL","metric":"Total size","direction":"lower","unit":"GB"},
    {"protocol":"UD reference tier Q2_K_XL","metric":"Native-to-quantized KL divergence","direction":"lower"},
    {"protocol":"UD reference tier Q2_K_XL","metric":"Native top-token agreement","direction":"higher","unit":"%"},
    {"protocol":"UD reference tier IQ3_XXS","metric":"Total size","direction":"lower","unit":"GB"},
    {"protocol":"UD reference tier IQ3_XXS","metric":"Native-to-quantized KL divergence","direction":"lower"},
    {"protocol":"UD reference tier IQ3_XXS","metric":"Native top-token agreement","direction":"higher","unit":"%"},
], [
    ({"method":"UD (reported)"}, "74.5 0.314739 79.691 78.9 0.224607 82.715 82.0 0.165120 85.414"),
    ({"method":"GSQ-RCO†"}, "75.840 0.221337 82.998 — — — 83.618 0.137169 86.898"),
    ({"method":"NatScale (ours)"}, "74.529 0.196894 84.721 78.859 0.146297 86.543 81.952 0.124359 87.623"),
],
    model="Qwen3.8-Flash-Next",
    benchmark="WikiText-2",
    notes="UD externally reported. Local GSQ-RCO† and NatScale scores use a shared stream and native reference. GSQ-RCO release sizes differ.")

table(8, "Table 3", [
    {"benchmark":"AIME 2025","metric":"Mean response accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GPQA Diamond","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"TruthfulQA","metric":"Binary accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench v6","metric":"Pass@1","unit":"%","direction":"higher"},
], [
    ({"method":"MxMoE"}, "63.33 73.23 93.54 57.14"),
    ({"method":"FRI-MxMoE"}, "50.00 67.68 92.03 51.43"),
    ({"method":"AlphaQ"}, "62.50 73.74 93.04 58.86"),
    ({"method":"MODE"}, "60.83 74.75 93.42 62.86"),
    ({"method":"GEMQ (alloc.)"}, "15.83 63.13 93.80 47.43"),
    ({"method":"NatScale (ours)"}, "68.33 78.28 94.05 61.14"),
],
    model="Qwen3.8-Flash-Next",
    mixed_precision="2.5 routed bpw",
    protocol="Thinking disabled")

coverage("Tables 1–3 include all routed-weight budgets, whole-model storage tiers and the downstream tasks. The joint versus separate scoring analysis in figures is excluded.")
