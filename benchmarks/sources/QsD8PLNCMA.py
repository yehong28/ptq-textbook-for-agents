# QsD8PLNCMA  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"5"},
], [
    ({"method":"fp16","model":"Qwen3-8B-Base"}, "6.99 70.42 76.82"),
    ({"method":"fp16","model":"Qwen3-14B-Base"}, "6.38 73.39 80.66"),
    ({"method":"fp16","model":"Qwen3-8B post-trained"}, "9.72 69.36 74.93"),
    ({"model":"Qwen3-8B-Base","method":"Qronos + HIP + MagR","training":"PTQ","effective_bits":"1.591"}, "22.80 46.67 25.93"),
    ({"model":"Qwen3-8B-Base","method":"PT²-LLM","training":"PTQ","effective_bits":"1.835"}, "67.95 44.88 26.52"),
    ({"model":"Qwen3-8B-Base","method":"PT²-LLM codes + our SD","training":"+SD","effective_bits":"1.835"}, "15.51 56.37 36.74"),
    ({"model":"Qwen3-8B-Base","method":"RoleQ-T","training":"PTQ","effective_bits":"1.590"}, "22.42±0.22 50.39±0.09 33.32±1.48"),
    ({"model":"Qwen3-8B-Base","method":"RoleQ-T","training":"+SD","effective_bits":"1.590"}, "11.33±0.06 60.33±0.27 47.59±2.72"),
    ({"model":"Qwen3-8B-Base","method":"QTEA","training":"PTQ","effective_bits":"2.281"}, "15.66 50.60 34.82"),
    ({"model":"Qwen3-8B-Base","method":"RoleQ-T + planes","training":"PTQ","effective_bits":"2.157"}, "11.32±0.01 59.51±0.30 56.04±0.03"),
    ({"model":"Qwen3-8B-Base","method":"RoleQ-T + planes","training":"+SD","effective_bits":"2.157"}, "9.30±0.02 65.89±0.34 62.75±0.41"),
    ({"model":"Qwen3-14B-Base","method":"RoleQ-T","training":"PTQ","effective_bits":"1.589"}, "18.10±0.42 55.50±1.11 44.72±0.41"),
    ({"model":"Qwen3-14B-Base","method":"RoleQ-T","training":"+SD","effective_bits":"1.589"}, "9.53±0.05 65.37±0.03 59.75±0.20"),
    ({"model":"Qwen3-14B-Base","method":"QTEA, released checkpoint","training":"PTQ","effective_bits":"2.257"}, "11.78 56.62 47.75"),
    ({"model":"Qwen3-14B-Base","method":"RoleQ-T + planes","training":"PTQ","effective_bits":"2.156"}, "10.11±0.04 65.69±0.20 62.00±0.34"),
    ({"model":"Qwen3-14B-Base","method":"RoleQ-T + planes","training":"+SD","effective_bits":"2.156"}, "8.05±0.04 69.21±0.01 68.31±0.15"),
    ({"model":"Qwen3-8B post-trained","method":"CAT-Q","training":"Learned, 60 epochs","effective_bits":"1.710"}, "27.68 61.03 52.92"),
    ({"model":"Qwen3-8B post-trained","method":"RoleQ-T, one plane","training":"+SD","effective_bits":"1.590"}, "19.59±1.58 59.96±0.32 48.41±1.46"),
    ({"model":"Qwen3-8B post-trained","method":"RoleQ-T-g128","training":"+SD","effective_bits":"1.711"}, "17.00±0.20 61.67±0.03 53.10±0.15"),
    ({"model":"Qwen3-8B post-trained","method":"RoleQ-T + planes","training":"+SD","effective_bits":"1.990"}, "15.30±0.36 64.57±0.28 61.82±0.15"),
],
    notes="Mean ± half-range for two-seed RoleQ results. Effective bits denote resident bits per weight.")

table(9, "Table 2", [
    {"model":"Qwen3-0.6B-Base"},
    {"model":"Qwen3-1.7B-Base"},
    {"model":"Qwen3-8B-Base"},
    {"model":"Qwen3-14B-Base"},
    {"model":"Llama-3.1-8B-Base"},
], [
    ({"method":"fp16","effective_bits":"16.000"}, "12.66 9.39 6.99 6.38 6.30"),
    ({"method":"Ternary: per-OC","effective_bits":"1.590"}, "387.2±34.0 222.3±8.0 35.47±0.52 37.89±0.65 114.4±8.6"),
    ({"method":"Ternary: per-IC","effective_bits":"1.590"}, "1187±226 305.0±19.8 33.39±1.70 42.60±0.48 669.9±28.1"),
    ({"method":"Ternary: RoleQ (ours)","effective_bits":"1.590"}, "351.9±21.8 136.2±8.8 31.28±0.77 25.25±0.34 58.13±2.29"),
    ({"method":"INT2-g128: per-OC","effective_bits":"2.156","group_size":"128"}, "79.87±1.65 37.87±0.45 13.11±0.08 10.90±0.05 49.7±14.0"),
    ({"method":"INT2-g128: per-IC","effective_bits":"2.156","group_size":"128"}, "139.1±9.7 41.43±1.30 13.83±0.10 11.64±0.05 23.28±0.81"),
    ({"method":"INT2-g128: RoleQ (ours)","effective_bits":"2.156","group_size":"128"}, "77.55±0.67 31.79±0.58 12.93±0.12 10.76±0.01 19.15±0.09"),
    ({"method":"Ternary + planes (ours)","effective_bits":"2.157"}, "53.96±1.43 29.41±0.92 12.83±0.05 12.19±0.14 15.39±0.08"),
    ({"method":"INT3: per-OC","effective_bits":"2.810"}, "19.89±0.09 33.76±0.21 7.97±0.02 7.17±0.01 8.29±0.02"),
    ({"method":"INT3: per-IC","effective_bits":"2.810"}, "25.52±0.57 25.98±0.38 8.17±0.01 8.08±0.01 90.9±6.6"),
    ({"method":"INT3: RoleQ (ours)","effective_bits":"2.810"}, "19.24±0.04 11.87±0.00 7.95±0.02 7.16±0.01 8.12±0.03"),
    ({"method":"INT4: per-OC","effective_bits":"3.910"}, "13.99±0.03 11.29±0.04 7.24±0.03 6.56±0.01 6.72±0.00"),
    ({"method":"INT4: per-IC","effective_bits":"3.910"}, "15.16±0.04 11.81±0.05 7.25±0.01 6.67±0.00 7.55±0.01"),
    ({"method":"INT4: RoleQ (ours)","effective_bits":"3.910"}, "13.86±0.04 9.90±0.02 7.20±0.03 6.53±0.01 6.70±0.00"),
    ({"method":"MXFP4: block of 32","effective_bits":"4.250"}, "14.12±0.01 10.10±0.00 7.19±0.01 6.54±0.01 6.79±0.00"),
],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    protocol="Matched PTQ, random Hadamard r1",
    notes="Mean ± half-range across two seeds, except for four seeds on Qwen3-8B-Base ternary per-IC, ternary RoleQ and INT2-g128 per-OC.")

table(9, "Table 3", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"5"},
], [
    ({"method":"One Plane","effective_bits":"1.590","training":"Scale distillation"}, "19.59±1.58 59.96±0.32 48.41±1.46"),
    ({"method":"Hessian × Weight","effective_bits":"1.988","training":"Scale distillation"}, "17.68±0.14 62.32±0.19 52.80±0.17"),
    ({"method":"Random Units","effective_bits":"1.991","training":"Scale distillation"}, "15.74±0.18 63.07±0.08 55.58±0.03"),
    ({"method":"Knowledge Fisher (Ours)","effective_bits":"1.990","training":"Scale distillation"}, "15.30±0.36 64.57±0.28 61.82±0.15"),
    ({"method":"Full Precision (FP16)","effective_bits":"16.000"}, "9.72 69.36 74.93"),
],
    model="Qwen3-8B post-trained",
    notes="Two seeds, mean ± half-range. Total bits per weight.")

coverage("Tables 1–3 include conversion stages, placement and selector comparisons. The higher-rate TWLA references in Table 1 have displaced labels and are excluded. Claimed rates and plots are omitted.")
