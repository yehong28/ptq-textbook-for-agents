# 6egpMpGwZE  Under review as a conference paper at ICLR 2027

table(9, "Table 2", [
    {"method":"FP16"},
    {"method":"SSDi8"},
    {"method":"R_QK (value)"},
    {"method":"R_QK + D_QK (value)"},
    {"method":"R_QK + D_QK (key)"},
], [
    ({"model":"Mamba-2 1.3B"}, "10.420 10.928 10.860 10.849 10.830"),
    ({"model":"Mamba-2 2.7B"}, "9.060 9.441 9.379 9.383 9.372"),
    ({"model":"Mamba-2 8B"}, "7.250 7.620 7.456 7.435 7.437"),
    ({"model":"Nemotron-H Base"}, "6.030 6.338 6.186 6.178 6.175"),
    ({"model":"Nemotron-H Reasoning"}, "8.423 8.921 8.666 8.650 8.670"),
],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower")

coverage("Table 2 includes all production perplexities with the value-side and key-side decay variants distinguished. Applicability, latency plots and appendix rows are excluded.")
