# ICLR | WuldvnhGHs

table(
    8, "Table 1",
    [
        {"benchmark": "MUSE News","metric": "KnowMem"},
        {"benchmark": "MUSE News","metric": "VerbMem"},
        {"benchmark": "MUSE News","metric": "PrivLeak"},
        {"benchmark": "MUSE News","metric": "MU"},
        {"benchmark": "MUSE News","metric": "NRD","direction": "lower"},
        {"benchmark": "MUSE Books","metric": "KnowMem"},
        {"benchmark": "MUSE Books","metric": "VerbMem"},
        {"benchmark": "MUSE Books","metric": "PrivLeak"},
        {"benchmark": "MUSE Books","metric": "MU"},
        {"benchmark": "MUSE Books","metric": "NRD","direction": "lower"},
    ],
    [
        ({"method": "Retrain","format": "FP"}, "32.42 20.50 -0.06 55.69 - 30.33 14.53 -0.14 68.98 -"),
        ({"method": "GA","format": "FP"}, "50.56 18.91 104.95 42.08 0.21 26.89 21.49 -58.15 53.29 0.14"),
        ({"method": "NPO","format": "FP"}, "31.51 21.72 -60.58 34.07 0.13 34.77 25.46 -60.67 62.02 0.14"),
        ({"method": "SimNPO","format": "FP"}, "52.96 21.48 104.51 40.33 0.22 29.08 16.35 -58.60 58.52 0.11"),
        ({"method": "Retrain","format": "4 bit"}, "34.65 17.47 -0.82 43.37 0.05 27.85 14.14 -4.64 59.20 0.04"),
        ({"method": "GA","format": "4 bit"}, "56.71 30.77 -98.32 44.60 0.23 32.87 47.63 -56.17 47.88 0.22"),
        ({"method": "NPO","format": "4 bit"}, "34.58 22.09 -61.54 33.09 0.14 39.05 68.64 -61.83 56.18 0.27"),
        ({"method": "SimNPO","format": "4 bit"}, "52.43 26.34 -86.97 39.61 0.21 39.73 91.08 -58.60 50.91 0.34"),
        ({"method": "GA+SURE","format": "4 bit"}, "33.53 20.19 -95.66 31.65 0.18 32.71 13.34 -56.68 50.96 0.13"),
        ({"method": "NPO+SURE","format": "4 bit"}, "35.55 18.04 -99.03 29.00 0.20 33.64 16.72 -59.46 45.21 0.15"),
        ({"method": "SimNPO+SURE","format": "4 bit"}, "34.68 19.97 -99.17 35.37 0.18 36.39 17.36 -68.51 53.95 0.15"),
        ({"method": "Ours","format": "4 bit"}, "32.97 20.68 -67.20 37.30 0.13 26.10 16.03 4.11 47.30 0.07"),
    ],
    model="Llama-2-7B",
)

coverage("Extracted Table 1 (p. 8). NRD measures normalized distance to the full-precision retrained reference. TOFU and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
