# 2608.21019  Target-Aware Calibration Data Selection for Preserving Uncertainty in

table(5, "Table 1", [
    {"metric":"Accuracy worse than FP","direction":"lower","unit":"%"},
    {"metric":"ECE worse than FP","direction":"lower","unit":"%"},
    {"metric":"NLL worse than FP","direction":"lower","unit":"%"},
    {"metric":"Brier worse than FP","direction":"lower","unit":"%"},
], [
    ({"method":"BNB-NF4"}, "84.7 66.7 84.7 81.9"),
    ({"method":"GPTQ-RandomQA"}, "83.3 61.1 76.4 86.1"),
    ({"method":"GPTQ-WikiText"}, "76.4 58.3 63.9 83.3"),
    ({"method":"GPTQ-C4"}, "83.3 65.3 68.1 77.8"),
    ({"method":"DPQ-s128-r75"}, "80.6 62.5 70.8 83.3"),
    ({"method":"DPQ-s128-r50"}, "79.2 58.3 65.3 80.6"),
],
    model="Eight-model aggregate",
    benchmark="Model–dataset settings",
    notes="Percentage of settings worse than the full-precision reference.")

table(7, "Table 2", [
    {"metric":"Rank","direction":"lower"},
    {"metric":"Agreement with FP","direction":"higher"},
    {"metric":"Boundary-accuracy deviation","direction":"lower"},
    {"metric":"Answerability-rate deviation","direction":"lower"},
    {"metric":"JSD","direction":"lower"},
], [
    ({"method":"DPQ-s128-r75"}, "6.20 0.8495 0.2125 0.1000 0.0158"),
    ({"method":"DPQ-boundary-random"}, "8.15 0.8413 0.2310 0.1135 0.0174"),
    ({"method":"DPQ-answerability-only"}, "8.18 0.8286 0.2592 0.1281 0.0205"),
    ({"method":"DPQ-entropy-only"}, "8.68 0.8270 0.2940 0.1470 0.0227"),
    ({"method":"DPQ-boundary-only"}, "9.06 0.8335 0.2520 0.1242 0.0197"),
    ({"method":"Uncertainty-only"}, "9.36 0.8261 0.2937 0.1461 0.0181"),
    ({"method":"Activation k-center"}, "9.39 0.8360 0.2530 0.1255 0.0187"),
    ({"method":"DPQ-s128-r0"}, "10.31 0.8097 0.3205 0.1598 0.0220"),
    ({"method":"GPTQ-RandomQA"}, "11.09 0.8266 0.2733 0.1351 0.0231"),
    ({"method":"DPQ-s128-r100"}, "12.44 0.8080 0.3340 0.1655 0.0215"),
    ({"method":"DPQ-s128-r50"}, "13.12 0.8140 0.3210 0.1602 0.0258"),
    ({"method":"GPTQ-WikiText"}, "17.29 0.7446 0.4553 0.2271 0.0387"),
],
    model="Eight-model aggregate",
    benchmark="SQuAD2")

table(8, "Table 4", [
    {"metric":"Rank","direction":"lower"},
    {"metric":"Top-five model–dataset pairs","direction":"higher"},
    {"metric":"Agreement with FP","direction":"higher"},
    {"metric":"JSD","direction":"lower"},
], [
    ({"method":"DPQ-confidence-only"}, "8.96 7 0.8357 0.0284"),
    ({"method":"GPTQ-TaskRandom"}, "9.12 11 0.8361 0.0276"),
    ({"method":"HighNLL-QA"}, "9.18 6 0.8327 0.0294"),
    ({"method":"DPQ-entropy-only"}, "9.30 10 0.8324 0.0296"),
    ({"method":"Uncertainty-only"}, "9.31 4 0.8318 0.0297"),
    ({"method":"LowDoubt-QA"}, "9.47 9 0.8328 0.0286"),
    ({"method":"Activation k-center"}, "9.53 12 0.8349 0.0299"),
    ({"method":"DPQ-s128-r50"}, "9.92 4 0.8322 0.0293"),
    ({"method":"BNB-NF4"}, "10.53 12 0.8637 0.0241"),
    ({"method":"DPQ-s128-r75"}, "11.88 3 0.8180 0.0324"),
],
    model="Eight-model aggregate",
    benchmark="Extra-MCQA, six datasets")

table(8, "Table 5", [
    {"metric":"Accuracy","direction":"higher"},
    {"metric":"Agreement with FP","direction":"higher"},
    {"metric":"JSD","direction":"lower"},
    {"metric":"Margin deviation","direction":"lower"},
], [
    ({"method":"Base"}, "0.6833 0.8245 0.0320 0.1533"),
    ({"method":"Adaptive temp."}, "0.6833 0.8245 0.0445 0.2385"),
    ({"method":"Option bias"}, "0.6985 0.8147 0.0328 0.1591"),
    ({"method":"Vector"}, "0.7029 0.7773 0.0519 0.2344"),
    ({"method":"Matrix"}, "0.6992 0.7723 0.0550 0.2380"),
    ({"method":"Dirichlet"}, "0.6989 0.7740 0.0548 0.2400"),
    ({"method":"Isotonic"}, "0.6991 0.7710 0.0561 0.2329"),
],
    model="Eight-model aggregate",
    benchmark="Extra-MCQA, six datasets",
    protocol="Post-hoc calibration")

coverage("Tables 1, 2, 4 and 5 record settings worse than FP, boundary preservation, broad MCQA and post-hoc controls. Table 3 is qualitative. Model-specific appendix tables are excluded.")
