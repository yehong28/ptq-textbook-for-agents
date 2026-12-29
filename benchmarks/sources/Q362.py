# Q362  Vector Quantization Prompting for Continual Learning

table(7, "Table 1", [
    {"protocol":"5-task","metric":"FAA"},
    {"protocol":"5-task","metric":"CAA"},
    {"protocol":"10-task","metric":"FAA"},
    {"protocol":"10-task","metric":"CAA"},
    {"protocol":"20-task","metric":"FAA"},
    {"protocol":"20-task","metric":"CAA"},
], [
    ({"method":"FT"}, "18.74±0.44 48.39±0.58 10.12±0.51 35.23±0.92 4.75±0.40 22.8±0.37"),
    ({"method":"FT++"}, "60.42±0.87 71.59±0.50 48.93±1.15 66.79±0.92 35.98±1.38 59.68±0.95"),
    ({"method":"L2P++"}, "70.83±0.58 78.34±0.47 69.29±0.73 78.30±0.69 65.89±1.30 77.15±0.65"),
    ({"method":"Deep L2P++"}, "73.93±0.37 80.14±0.54 71.66±0.64 79.63±0.90 68.42±1.20 78.68±1.03"),
    ({"method":"DualPrompt"}, "73.05±0.50 79.47±0.40 71.32±0.62 78.94±0.72 67.87±1.39 77.42±0.80"),
    ({"method":"CODA-P"}, "76.51±0.38 82.04±0.54 75.45±0.56 81.59±0.82 72.37±1.19 79.88±1.06"),
    ({"method":"HiDe-Prompt*"}, "76.29±0.10 78.77±0.11 76.74±0.18 78.76±0.11 76.46±0.06 78.76±0.11"),
    ({"method":"EvoPrompt"}, "77.16±0.18 82.22±0.54 76.83±0.08 82.09±0.68 74.41±0.23 80.96±1.42"),
    ({"method":"VQ-Prompt"}, "79.23±0.29 82.96±0.50 78.71±0.22 83.24±0.68 78.10±0.22 82.70±1.16"),
],
    model="ViT-Base",
    direction="higher",
    benchmark="ImageNet-R",
    training="ImageNet-1K pre-training")

table(7, "Table 1", [
    {"protocol":"5-task"},
    {"protocol":"10-task"},
    {"protocol":"20-task"},
], [
    ({"method":"Joint-Train."}, "82.06 82.06 82.06"),
],
    model="ViT-Base",
    direction="higher",
    benchmark="ImageNet-R",
    training="ImageNet-1K pre-training",
    metric="Joint training reference",
    notes="One merged reference cell per task split.")

table(7, "Table 2", [
    {"protocol":"10-task","metric":"FAA"},
    {"protocol":"10-task","metric":"CAA"},
], [
    ({"method":"FT"}, "29.21±0.18 37.37±0.89"),
    ({"method":"FT++"}, "49.91±0.42 74.76±0.93"),
    ({"method":"LwF"}, "64.83±1.03 -"),
    ({"method":"L2P++"}, "82.50±1.10 88.96±0.82"),
    ({"method":"Deep L2P++"}, "84.30±1.03 90.50±0.69"),
    ({"method":"DualPrompt"}, "66.00±0.57 77.92±0.50"),
    ({"method":"CODA-P"}, "70.03±0.47 74.26±0.24"),
    ({"method":"EvoPrompt"}, "87.97±0.30 92.26±0.86"),
    ({"method":"VQ-Prompt"}, "88.73±0.27 92.84±0.73"),
],
    model="ViT-Base",
    direction="higher",
    benchmark="Split CIFAR-100",
    training="ImageNet-1K pre-training")

table(7, "Table 2", [
    {"protocol":"10-task"},
], [
    ({"method":"Joint-Train."}, "91.38"),
],
    model="ViT-Base",
    direction="higher",
    benchmark="Split CIFAR-100",
    training="ImageNet-1K pre-training",
    metric="Joint training reference",
    notes="One merged reference cell per task split.")

table(7, "Table 3", [
    {"protocol":"10-task","metric":"FAA"},
    {"protocol":"10-task","metric":"CAA"},
], [
    ({"method":"FT"}, "11.04±0.78 31.96±0.74"),
    ({"method":"FT++"}, "37.81±2.86 63.55±1.62"),
    ({"method":"LwF"}, "69.75±1.37 80.45±2.08"),
    ({"method":"BiC"}, "81.91±2.59 89.92±1.57"),
    ({"method":"DualPrompt"}, "66.00±0.57 77.92±0.50"),
    ({"method":"CODA-P"}, "70.03±0.47 74.26±0.24"),
    ({"method":"∗SLCA"}, "84.71±0.40 90.94±0.68"),
    ({"method":"HiDe-Prompt"}, "86.61±0.18 87.01±0.03"),
    ({"method":"VQ-Prompt"}, "86.72±0.94 90.33±1.03"),
],
    model="ViT-Base",
    direction="higher",
    benchmark="Split CUB-200",
    training="ImageNet-21K pre-training")

table(7, "Table 3", [
    {"protocol":"10-task"},
], [
    ({"method":"Joint-Train."}, "88.00"),
],
    model="ViT-Base",
    direction="higher",
    benchmark="Split CUB-200",
    training="ImageNet-21K pre-training",
    metric="Joint training reference",
    notes="One merged reference cell per task split.")

coverage("Tables 1–3 cover continual learning on all three datasets. The joint-training reference is recorded once per split. Table 1 marks the HiDe-Prompt reproduction and Table 3 marks SLCA with the unfrozen backbone. Additional regimes and classifier ablations remain outstanding.")
