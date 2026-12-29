# Error Compensated Quantized SGD and its Applications to Large-scale Distributed Optimization
table(7,"Table 1",[dict(metric="loss",direction="lower"),dict(metric="communication",unit="bits",direction="lower"),dict(metric="compression ratio",unit="×",direction="higher")],[
    (dict(method="32BIT-FP", benchmark="YearPredictionMSD"), "4.99e3 2.88e6 -"),
    (dict(method="1BIT-SGD", benchmark="YearPredictionMSD"), "6.57e3 1.51e5 19.07"),
    (dict(method="TERNGRAD", benchmark="YearPredictionMSD"), "5.04e3 1.41e5 20.43"),
    (dict(method="QSGD", benchmark="YearPredictionMSD"), "5.11e3 1.17e5 24.63"),
    (dict(method="ECQ-SGD", benchmark="YearPredictionMSD"), "5.00e3 1.22e5 23.62"),
    (dict(method="32BIT-FP", benchmark="Gisette"), "1.16e−1 1.60e8 -"),
    (dict(method="1BIT-SGD", benchmark="Gisette"), "1.47e−1 2.59e6 61.75"),
    (dict(method="TERNGRAD", benchmark="Gisette"), "1.16e−1 4.62e6 34.67"),
    (dict(method="QSGD", benchmark="Gisette"), "1.48e−1 5.88e5 272.18"),
    (dict(method="ECQ-SGD", benchmark="Gisette"), "1.16e−1 5.68e5 281.88"),
],model="Linear model")
table(8,"Table 2",[dict(metric="classification error")],[
    (dict(protocol="α=0.01, β=0.90"), "12.05"),
    (dict(protocol="α=0.001, β=1.00"), "9.18"),
    (dict(protocol="α=0.01, β=0.95"), "11.47"),
    (dict(protocol="α=0.003, β=1.00"), "9.06"),
    (dict(protocol="α=0.01, β=0.98"), "10.69"),
    (dict(protocol="α=0.010, β=1.00"), "8.25"),
    (dict(protocol="α=0.01, β=0.99"), "9.64"),
    (dict(protocol="α=0.030, β=1.00"), "8.18"),
    (dict(protocol="α=0.01, β=1.00"), "8.25"),
    (dict(protocol="α=0.100, β=1.00"), "8.22"),
    (dict(protocol="α=0.150, β=1.00"), "N/A"),
],model="ResNet-20",benchmark="CIFAR-10",method="ECQ-SGD",unit="%",direction="lower")
coverage("Tables 1 and 2 on gradient communication and CIFAR-10 hyperparameters. Curves excluded.")
