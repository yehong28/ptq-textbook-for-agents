# Q236  Q-Tab: Quantized Tabular Data Generator

table(8, "Table 1", [
    {"benchmark":"Adult","metric":"AUC","direction":"higher"},
    {"benchmark":"Default","metric":"AUC","direction":"higher"},
    {"benchmark":"Shoppers","metric":"AUC","direction":"higher"},
    {"benchmark":"Magic","metric":"AUC","direction":"higher"},
    {"benchmark":"Beijing","metric":"RMSE","direction":"lower"},
    {"benchmark":"News","metric":"RMSE","direction":"lower"},
    {"benchmark":"Average gap","metric":"MLE gap","direction":"lower","unit":"%"},
], [
    ({"method":"Real"}, ".927±.001 .771±.003 .925±.002 .946±.002 .445±.007 .834±.018 0.0"),
    ({"method":"CTGAN"}, ".881±.002 .732±.007 .860±.018 .882±.003 1.076±.034 .871±.020 28.3"),
    ({"method":"TVAE"}, ".878±.002 .736±.005 .903±.007 .917±.003 1.081±.023 .954±.010 28.8"),
    ({"method":"TabNat"}, ".904±.002 .748±.007 .912±.004 - .653±.013 .873±.004 11.7"),
    ({"method":"TabDDPM"}, ".837±.012 .762±.003 .914±.004 .934±.003 .598±.012 - 9.5"),
    ({"method":"TabSyn"}, ".907±.001 .754±.006 .912±.007 .937±.002 .568±.012 .851±.024 6.1"),
    ({"method":"TabDiff"}, ".912±.002 .760±.006 .919±.005 .938±.003 .568±.017 .865±.025 6.0"),
    ({"method":"Q-Tab (ours)"}, ".911±.001 .762±.004 .919±.003 .934±.003 .536±.011 .854±.018 4.6"),
],
    model="XGBoost",
    protocol="Machine-learning efficiency, 20 seeds, real evaluation data",
    notes="The real-data baseline accompanies the synthetic training sets. A dash indicates out of memory in this table.")

table(8, "Table 2", [
    {"benchmark":"Adult","metric":"AUC","direction":"higher"},
    {"benchmark":"Default","metric":"AUC","direction":"higher"},
    {"benchmark":"Shoppers","metric":"AUC","direction":"higher"},
    {"benchmark":"Magic","metric":"AUC","direction":"higher"},
    {"benchmark":"Average improvement","metric":"Improvement","direction":"higher","unit":"%"},
], [
    ({"method":"Predicted by XGBoost","model":"XGBoost"}, "92.7 77.1 92.5 94.6 0.0"),
    ({"method":"TABSYN","model":"TABSYN"}, "92.7 87.0 96.47 86.1 2.03"),
    ({"method":"TABDIFF (ω = 0.6)","model":"TABDIFF (ω = 0.6)"}, "93.2 85.6 96.07 92.6 3.33"),
    ({"method":"Q-Tab (ours)","model":"Q-Tab (ours)"}, "93.6 86.9 96.1 95.2 4.02"),
],
    protocol="Direct label prediction")

coverage("Tables 1 and 2 cover machine-learning efficiency and direct prediction on their respective printed scales. Privacy, bit-flip and ablation tables are outstanding.")
