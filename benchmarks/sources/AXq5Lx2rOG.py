# AXq5Lx2rOG  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"benchmark":"Geometry3K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MathVista","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MathVision","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WeMath","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"LogicVista","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMMU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Six tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Base","checkpoint":"Initial model"}, "47.42 53.20 15.95 49.66 35.49 44.11 40.97"),
    ({"method":"BF16","checkpoint":"Step 400"}, "49.42 59.40 23.42 55.69 36.61 43.78 44.72"),
    ({"method":"Native","checkpoint":"Step 400"}, "46.09 60.60 0.00 47.64 34.38 43.33 38.67"),
    ({"method":"TIS","checkpoint":"Step 400"}, "52.58 61.50 22.11 44.48 36.61 43.11 43.40"),
    ({"method":"AIS","checkpoint":"Step 400"}, "51.08 60.10 20.82 37.36 36.38 41.22 41.16"),
    ({"method":"Ours","checkpoint":"Step 400"}, "52.41 59.60 21.64 57.87 35.94 44.11 45.26"),
],
    model="Qwen2.5-Omni-3B",
    protocol="Offline BF16 evaluation")

table(8, "Table 1", [
    {"benchmark":"AIME24","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"AMC23","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Four tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Base","checkpoint":"Initial model"}, "26.15 17.40 58.91 76.50 44.74"),
    ({"method":"BF16","checkpoint":"Step 350"}, "43.85 29.48 76.41 84.15 58.47"),
    ({"method":"Native","checkpoint":"Step 350"}, "37.08 24.06 62.19 86.15 52.37"),
    ({"method":"TIS","checkpoint":"Step 350"}, "37.08 32.08 68.75 83.60 55.38"),
    ({"method":"AIS","checkpoint":"Step 350"}, "45.21 34.58 82.81 86.25 62.21"),
    ({"method":"Ours","checkpoint":"Step 350"}, "46.67 33.85 77.66 85.10 60.82"),
],
    model="Qwen3-8B-Instruct",
    protocol="Offline BF16 evaluation")

coverage("Table 1 includes the initial model and all training comparisons for both benchmark suites. Training trajectories and efficiency plots are excluded.")
