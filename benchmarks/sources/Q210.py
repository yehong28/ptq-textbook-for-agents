# Q210  Log-Normal Multiplicative Dynamics for Stable Low-Precision Deep Learning

table(7, "Table 1", [
    {"split":"train","metric":"Top-1 accuracy","unit":"%","direction":"higher"},
    {"split":"train","metric":"Top-5 accuracy","unit":"%","direction":"higher"},
    {"split":"test","metric":"Top-1 accuracy","unit":"%","direction":"higher"},
    {"split":"test","metric":"Top-5 accuracy","unit":"%","direction":"higher"},
    {"metric":"Weight norm"},
], [
    ({"method":"AdamW","format":"bfloat16"}, "93.67±0.06 97.83±0.03 68.11±0.38 86.63±0.21 260.7±0.5"),
    ({"method":"AdamW","format":"MXFP6"}, "93.41±0.12 97.73±0.04 67.98±0.27 86.54±0.15 261.5±0.4"),
    ({"method":"Madam","format":"bfloat16"}, "84.36±0.03 94.27±0.02 60.14±0.31 81.45±0.18 577.3±0.9"),
    ({"method":"Madam","format":"MXFP6"}, "12.11±0.17 27.88±0.30 13.47±0.16 30.59±0.27 72.6±0.4"),
    ({"method":"LMD","format":"bfloat16"}, "79.84±0.16 93.53±0.06 77.06±0.08 93.35±0.04 55.2±0.1"),
    ({"method":"LMD","format":"MXFP6"}, "79.74±0.34 93.50±0.14 77.15±0.08 93.42±0.05 55.5±0.3"),
],
    model="Vision Transformer",
    benchmark="ImageNet",
    notes="Mean ± std, n=3.")

table(7, "Table 2", [
    {"protocol":"sequence length 1024","metric":"Validation loss","direction":"lower"},
    {"protocol":"sequence length 1024","metric":"Weight norm"},
    {"protocol":"sequence length 4096","metric":"Validation loss","direction":"lower"},
    {"protocol":"sequence length 4096","metric":"Weight norm"},
], [
    ({"method":"AdamW","format":"bfloat16"}, "2.937±0.000 392.7±0.4 4.791±2.018 931.7±70.5"),
    ({"method":"AdamW","format":"MXFP6"}, "3.015±0.000 424.9±0.3 2.980±0.002 426.1±0.2"),
    ({"method":"Madam","format":"bfloat16"}, "3.315±0.001 762.4±0.6 3.303±0.003 765.1±3.4"),
    ({"method":"Madam","format":"MXFP6"}, "4.620±0.006 212.4±1.3 4.575±0.015 221.2±1.5"),
    ({"method":"LMD","format":"bfloat16"}, "2.961±0.002 217.2±4.5 2.926±0.006 212.9±2.1"),
    ({"method":"LMD","format":"MXFP6"}, "2.971±0.001 215.3±2.9 2.927±0.002 216.9±0.9"),
],
    benchmark="OpenWebText",
    model="GPT-2",
    notes="Mean ± std, n=3.")

coverage("Both main-body tables include train and test metrics where shown and the weight norms. Plots and appendix comparisons are omitted.")
