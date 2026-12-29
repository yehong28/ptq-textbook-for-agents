# DAdaQuant: Doubly-adaptive quantization for communication-efficient Federated Learning
pairs=[("Synthetic","MLR"),("FEMNIST","2-layer CNN"),("Sent140","2-layer LSTM"),("Shakespeare","2-layer LSTM"),("CelebA","4-layer CNN")]
table(6,"Table 2",[dict(model=m,benchmark=b) for b,m in pairs],[
    (dict(method="Uncompressed",metric="Top-1 test accuracy"),["78.3 ± 0.3","77.7 ± 0.4","69.7 ± 0.5","49.9 ± 0.3","90.4 ± 0.0"]),
    (dict(method="Federated QSGD",metric="Top-1 test accuracy difference vs uncompressed"),["−0.1 ± 0.1","+0.7 ± 0.5","−0.0 ± 0.5","−0.5 ± 0.6","−0.1 ± 0.1"]),
    (dict(method="FP8",metric="Top-1 test accuracy difference vs uncompressed"),["+0.1 ± 0.4","−0.1 ± 0.4","−0.2 ± 0.5","−0.2 ± 0.4","+0.0 ± 0.1"]),
    (dict(method="FedPAQ (FxPQ)",metric="Top-1 test accuracy difference vs uncompressed"),["−0.1 ± 0.1","+0.7 ± 0.5","−0.0 ± 0.5","−0.5 ± 0.6","−0.1 ± 0.1"]),
    (dict(method="FxPQ + GZip",metric="Top-1 test accuracy difference vs uncompressed"),["−0.1 ± 0.1","+0.6 ± 0.2","−0.0 ± 0.6","−0.5 ± 0.6","−0.1 ± 0.2"]),
    (dict(method="UVeQFed",metric="Top-1 test accuracy difference vs uncompressed"),["−0.5 ± 0.2","−2.8 ± 0.5","+0.0 ± 0.2","−0.0 ± 0.4","−0.4 ± 0.3"]),
    (dict(method="DAdaQuant",metric="Top-1 test accuracy difference vs uncompressed"),["−0.2 ± 0.4","+0.7 ± 0.1","−0.1 ± 0.4","−0.6 ± 0.5","−0.1 ± 0.1"]),
    (dict(method="DAdaQuanttime",metric="Top-1 test accuracy difference vs uncompressed"),["−0.1 ± 0.5","+0.8 ± 0.2","−0.1 ± 0.6","−0.5 ± 0.5","−0.1 ± 0.2"]),
    (dict(method="DAdaQuantclients",metric="Top-1 test accuracy difference vs uncompressed"),["+0.0 ± 0.3","+0.7 ± 0.4","+0.1 ± 0.6","−0.4 ± 0.5","−0.1 ± 0.0"]),
],unit="%",direction="higher")
table(6,"Table 2",[dict(model=m,benchmark=b) for b,m in pairs],[
    (dict(method="Federated QSGD"),"17 2809 90 9.5 648"),
    (dict(method="FP8"),"4.0 4.0 4.0 4.0 4.0"),
    (dict(method="FedPAQ (FxPQ)"),"6.4 11 4.0 3.2 6.4"),
    (dict(method="FxPQ + GZip"),"14 1557 71 9.3 494"),
    (dict(method="UVeQFed"),"0.6 12 15 7.9 31"),
    (dict(method="DAdaQuant"),"48 4772 108 21 775"),
    (dict(method="DAdaQuanttime"),"37 4518 93 12 716"),
    (dict(method="DAdaQuantclients"),"26 3017 105 16 700"),
],metric="Uplink compression vs uncompressed",unit="×",direction="higher")
coverage("Table 2 accuracy, signed differences with standard deviations and communication factors vs uncompressed. Omits raw bytes and factors vs QSGD.")
