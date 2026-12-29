# Q380  Generalizing CNNs to graphs with learnable neighborhood quantization

table(7, "Table 1", [
    {"model":"CNN","method":"CNN"},
    {"model":"QGCN","method":"QGCN"},
], [
    ({"benchmark":"MNIST"}, "98.92±0.10 98.98±0.04"),
    ({"benchmark":"FashionMNIST"}, "92.56±0.18 92.39±0.13"),
    ({"benchmark":"CIFAR-10"}, "80.21±0.29 79.59±0.35"),
],
    metric="Accuracy",
    direction="higher",
    split="Test",
    notes="Mean ± standard deviation. The quantization acts on graph neighborhoods.")

table(7, "Table 2", [
    {"model":"QGRN","method":"QGRN"},
    {"model":"SGCN","method":"SGCN"},
], [
    ({"benchmark":"NS-Binary"}, "99.67±00.23 99.67±00.23"),
    ({"benchmark":"NS-Denary-1"}, "97.47±01.01 94.23±01.32"),
    ({"benchmark":"NS-Denary-2"}, "95.13±05.21 93.33±05.77"),
    ({"benchmark":"AIDS"}, "99.50±00.14 99.25±01.07"),
    ({"benchmark":"Letter (high)"}, "94.10±00.81 93.21±00.79"),
    ({"benchmark":"Letter (low)"}, "99.81±00.23 99.62±00.14"),
    ({"benchmark":"Letter (med)"}, "97.14±00.71 95.24±00.79"),
],
    metric="Accuracy",
    direction="higher",
    split="Test",
    notes="Mean ± standard deviation. The quantization acts on graph neighborhoods.")

coverage("Tables 1 and 2 cover standard image and custom graph test accuracies. Complexity columns and the other graph and EEG datasets are outstanding.")
