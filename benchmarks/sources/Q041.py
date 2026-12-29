# Correlated Quantization for Distributed Mean Estimation and Optimization
table(9,"Table 2",[
    dict(model="Distributed k-means",metric="Objective",direction="lower"),
    dict(model="Distributed power iteration",metric="Error",direction="lower"),
    dict(model="Logistic regression",metric="FedAvg accuracy",direction="higher",unit="%")],[
    (dict(method="No quantization"), "39.43(0.12) 0.008(0.000) 89.31(0.01)"),
    (dict(method="Independent"), "42.98(0.23) 0.242(0.005) 87.38(0.30)"),
    (dict(method="Independent + Rotation"), "68.85(2.81) 0.267(0.016) 89.11(0.06)"),
    (dict(method="TernGrad (log2(3) bits)"), "42.07(0.09) 0.100(0.001) 88.50(0.03)"),
    (dict(method="Structured DRIVE"), "46.93(0.17) 0.370(0.001) 89.00(0.03)"),
    (dict(method="Correlated"), "39.97(0.13) 0.055(0.002) 88.39(0.12)"),
    (dict(method="Correlated + Rotation"), "42.21(0.17) 0.059(0.002) 89.20(0.04)"),
],benchmark="MNIST",notes="Two levels for quantized methods except TernGrad with three.")
coverage("Table 2 objective, error and accuracy. Table 1 compression MSE omitted.")
