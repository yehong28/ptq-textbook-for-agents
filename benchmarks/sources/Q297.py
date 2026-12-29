# Q297  QuPeD: Quantized Personalization via Distillation with Applications to Federated Learning

table(8, "Table 1", [
    {"model":"ResNet-20"},
    {"model":"ResNet-32"},
], [
    ({"method":"Full Precision (FP)"}, "92.05 92.95"),
    ({"method":"ProxQuant [1] (1bit)"}, "90.69 91.55"),
    ({"method":"BinaryRelax [33] (1bit)"}, "87.82 90.65"),
    ({"method":"Algorithm1 (1bit)"}, "91.17 92.20"),
    ({"method":"Algorithm1 (2bits)"}, "91.45 92.47"),
],
    split="test",
    metric="Accuracy",
    direction="higher",
    unit="%",
    benchmark="CIFAR-10",
    protocol="Centralized")

table(9, "Table 2", [
    {"benchmark":"FEMNIST","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FedAvg (FP)"}, "94.92±0.04 61.40±0.29"),
    ({"method":"Local Training (FP)"}, "94.86±0.93 71.57±0.28"),
    ({"method":"Local Training (2 Bits)"}, "93.95±0.23 70.87±0.15"),
    ({"method":"Local Training (1 Bit)"}, "93.00±0.50 69.05±0.13"),
    ({"method":"QuPeD (FP)"}, "97.31±0.12 75.06±0.40"),
    ({"method":"QuPeD (2 Bits)"}, "96.73±0.27 74.58±0.44"),
    ({"method":"QuPeD (1 Bit)"}, "95.15±0.21 71.20±0.33"),
    ({"method":"QuPeL (2 Bits)"}, "96.10±0.14 73.52±0.51"),
    ({"method":"QuPeL (1 Bits)"}, "94.06±0.28 71.01±0.32"),
    ({"method":"pFedMe (FP) [7]"}, "96.60±0.37 73.66±0.65"),
    ({"method":"Per-FedAvg (FP) [8]"}, "97.16±0.21 74.15±0.41"),
    ({"method":"Federated ML (FP) [29]"}, "96.32±0.32 74.34±0.30"),
],
    model="CNN1",
    split="test",
    protocol="Full participation")

table(9, "Table 3", [
    {"benchmark":"MNIST (K/n = 0.1)","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"FEMNIST (K/n = 1/3)","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FedAvg (FP)"}, "92.87±0.05 91.30±0.43"),
    ({"method":"QuPeD (FP)"}, "98.17±0.32 94.93±0.25"),
    ({"method":"QuPeD (2 Bits)"}, "98.01±0.15 94.56±0.18"),
    ({"method":"QuPeD (1 Bit)"}, "97.58±0.23 92.52±0.64"),
    ({"method":"pFedMe (FP) [7]"}, "97.79±0.03 93.70±0.39"),
    ({"method":"Per-FedAvg (FP) [8]"}, "95.80±0.29 92.10±0.22"),
    ({"method":"Federated ML (FP) [29]"}, "98.03±0.31 92.73±0.36"),
],
    model="CNN1",
    split="test",
    protocol="Client sampling")

table(10, "Table 4", [
    {"benchmark":"FEMNIST","metric":"Accuracy","unit":"%","direction":"higher","method":"Local Training"},
    {"benchmark":"FEMNIST","metric":"Accuracy","unit":"%","direction":"higher","method":"QuPeD"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","method":"Local Training"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","method":"QuPeD"},
], [
    ({"model":"CNN1(FP) + CNN2(FP)"}, "93.41±0.82 97.44±0.14 72.81±0.03 75.50±0.25"),
    ({"model":"CNN1(2 Bits)+CNN2(FP)"}, "92.70±1.09 97.01±0.05 72.42±0.17 75.08±0.18"),
    ({"model":"CNN1(2 Bits)+CNN1(FP)"}, "93.56±0.38 96.96±0.15 71.23±0.08 74.84±0.30"),
    ({"model":"CNN1(2 Bits)+CNN2(2 Bits)"}, "91.11±0.23 96.64±0.31 72.15±0.47 74.64±0.27"),
],
    split="test",
    protocol="Heterogeneous resources")

coverage("Tables 1–4 include centralized and personalized training, full participation, client sampling and heterogeneous resources. Uncertainties are retained. Appendix E is excluded.")
