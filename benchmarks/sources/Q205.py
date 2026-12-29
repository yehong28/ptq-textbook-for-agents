# Q205  No Retraining at Edge: Efficient Resource-Aware Mixed-Precision Quantization via Federated Supernet Learning

table(7, "Table 1", [
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 0.1"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 0.5"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 1"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 0.1"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 0.5"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 1"},
    {"benchmark":"Tiny-ImageNet","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 0.1"},
    {"benchmark":"Tiny-ImageNet","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 0.5"},
    {"benchmark":"Tiny-ImageNet","metric":"Accuracy","unit":"%","direction":"higher","protocol":"10 clients, α = 1"},
], [
    ({"method":"FedAvg","weight_bits":"32","activation_bits":"32","training":"Retraining ✓"}, "70.65 85.45 89.25 43.45 49.04 49.6 30.37 36.54 38.21"),
    ({"method":"FedProx","weight_bits":"32","activation_bits":"32","training":"Retraining ✓"}, "70.89 86.60 88.81 43.78 48.49 48.54 29.99 37.14 37.43"),
    ({"method":"UVeQFed","weight_bits":"32","activation_bits":"32","training":"Retraining ✓"}, "56.80 76.70 81.50 38.60 46.50 48.80 21.30 34.30 37.40"),
    ({"method":"FedWS","weight_bits":"32","activation_bits":"32","training":"Retraining ✓"}, "85.94 91.0 92.47 64.14 69.31 70.14 47.05 54.23 55.26"),
    ({"method":"FedPAQ","weight_bits":"32","activation_bits":"32","training":"Retraining ✓"}, "66.81 81.33 85.36 38.06 43.39 44.41 28.54 33.58 34.68"),
    ({"method":"FedHQ+","weight_bits":"32","activation_bits":"32","training":"Retraining ✓"}, "66.89 81.37 85.32 38.22 42.91 44.77 28.59 34.24 35.55"),
    ({"method":"AQFL","weight_bits":"MP","activation_bits":"4","training":"Retraining ✓"}, "44.30 58.00 62.10 23.80 32.90 36.10 17.10 23.50 25.30"),
    ({"method":"FedMPQ","weight_bits":"MP","activation_bits":"4","training":"Retraining ✓"}, "49.10 67.10 69.30 31.70 41.10 43.60 20.30 27.00 28.20"),
    ({"method":"DFMPQ (ours)","weight_bits":"3MP","activation_bits":"3MP","training":"Retraining ×"}, "78.86 80.24 89.27 62.22 64.15 66.62 64.95 67.29 68.05"),
],
    model="ResNet-18",
    split="test")

table(7, "Table 2", [
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"N = 10, α = 0.5"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"N = 20, α = 0.5"},
    {"benchmark":"CIFAR-10","metric":"Accuracy","unit":"%","direction":"higher","protocol":"N = 40, α = 0.5"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","protocol":"N = 10, α = 0.5"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","protocol":"N = 20, α = 0.5"},
    {"benchmark":"CIFAR-100","metric":"Accuracy","unit":"%","direction":"higher","protocol":"N = 40, α = 0.5"},
], [
    ({"method":"FP32"}, "77.5 68.1 64.5 47.0 40.1 35.0"),
    ({"method":"FedPAQ"}, "77.0 61.5 59.9 46.8 38.9 33.1"),
    ({"method":"UVeQFed"}, "76.7 66.4 63.2 46.5 39.5 34.1"),
    ({"method":"FPQ8"}, "68.4 56.3 48.4 41.3 36.2 31.9"),
    ({"method":"AQFL"}, "58.0 49.7 37.3 32.9 20.4 13.9"),
    ({"method":"FedMPQ"}, "67.1 56.8 45.4 41.1 26.1 19.9"),
    ({"method":"DFMPQ","mixed_precision":"3 bits on average for weights and activations"}, "80.24 79.14 75.42 64.15 57.61 36.64"),
],
    model="ResNet-18",
    split="test")

coverage("Tables 1–2 include both heterogeneity and client-count sweeps. MP and 3MP retain the printed mixed-precision labels. Table 3 aggregation variants and figure data are omitted.")
