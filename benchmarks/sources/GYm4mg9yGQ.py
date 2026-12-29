# GYm4mg9yGQ  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"method":"Top-128"},
    {"method":"Random-128"},
], [
    ({"model":"Llama","split":"W2C","protocol":"Restore loss-reducing","metric":"reversal rate"}, "58.18 3.64"),
    ({"model":"Llama","split":"C2W","protocol":"Amplify loss-reducing","metric":"repair rate"}, "33.33 0.00"),
    ({"model":"Llama","split":"C2W","protocol":"Restore loss-increasing","metric":"repair rate"}, "38.60 0.00"),
    ({"model":"Qwen","split":"W2C","protocol":"Restore loss-reducing","metric":"reversal rate"}, "74.60 4.76"),
    ({"model":"Qwen","split":"C2W","protocol":"Amplify loss-reducing","metric":"repair rate"}, "60.66 3.28"),
    ({"model":"Qwen","split":"C2W","protocol":"Restore loss-increasing","metric":"repair rate"}, "65.57 1.64"),
],
    benchmark="MMLU",
    unit="%",
    notes="Selected transition cohort only. Rates are conditional on the selected questions.")

coverage("Table 1 includes conditional reversal and repair rates on selected cohorts. These are not whole-benchmark accuracies. Rank-eight concentration and supplementary diagnostics are excluded.")
