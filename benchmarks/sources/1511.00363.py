# BinaryConnect (2015)
err = dict(metric="test error rate", split="test", direction="lower", unit="%")
table(4, "Table 1", [dict(training=s) for s in ("No learning rate scaling", "Learning rate scaling")], [
    (dict(method="SGD"), "- 11.45"),
    (dict(method="Nesterov momentum"), "15.65 11.30"),
    (dict(method="ADAM"), "12.81 10.47"),
], model="Small CNN", benchmark="CIFAR-10", **err)
sets = [dict(benchmark="MNIST", model="MLP, 3 hidden layers of 1024 units"), dict(benchmark="CIFAR-10", model="CNN, Eq. (5)"),
        dict(benchmark="SVHN", model="CNN")]
table(5, "Table 2", sets, [
    (dict(method="No regularizer"), ["1.30 ± 0.04", "10.64", "2.44"]),
    (dict(method="BinaryConnect (det.)", weight_bits="1", protocol="Binary weights at inference"), ["1.29 ± 0.08", "9.90", "2.30"]),
    (dict(method="BinaryConnect (stoch.)", training="1-bit propagation", protocol="Real-valued weights at inference"), ["1.18 ± 0.04", "8.27", "2.15"]),
    (dict(method="50% Dropout"), ["1.01 ± 0.04", "-", "-"]),
], **err)
table(5, "Table 2", [dict(benchmark=b) for b in ("MNIST", "CIFAR-10", "SVHN")], [
    (dict(model="Maxout Networks", method="Maxout Networks [29]"), "0.94 11.68 2.47"),
    (dict(model="Deep L2-SVM", method="Deep L2-SVM [30]"), "0.87 - -"),
    (dict(model="Network in Network", method="Network in Network [31]"), "- 10.41 2.35"),
    (dict(model=None, method="DropConnect [21]"), "- - 1.94"),
    (dict(model="Deeply-Supervised Nets", method="Deeply-Supervised Nets [32]"), "- 9.78 1.92"),
], notes="Comparison row from the literature.", **err)
coverage("Main-body Tables 1–2. Verified sparse columns in the PDF. §2.6 uses real weights at test time in stochastic BinaryConnect. Excludes figures and text-only results.")
