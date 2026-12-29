# Multi-Precision Policy Enforced Training (MuPPET) : A Precision-Switching Strategy for Quantised Fixed-Point Training of CNNs
table(6,"Table 1",[dict(benchmark=b,method=m,metric=k,unit=u) for b in ["CIFAR-10","CIFAR-100","ImageNet"]
    for m,k,u in [("FP32","Top-1 accuracy","%"),("MuPPET","Top-1 accuracy","%"),("MuPPET","Difference","pp")]],[
    (dict(model="AlexNet"), "75.45 74.49 -0.96 39.20 38.19 -0.99 56.21 55.33 -0.88"),
    (dict(model="ResNet"), "90.08 90.86 0.78 64.60 65.80 1.20 69.48 69.09 -0.39"),
    (dict(model="GoogLeNet"), "89.23 89.47 0.24 62.90 65.70 2.80 59.15 63.70 4.55"),
],direction="higher",notes="ImageNet is ILSVRC12 validation. Authors flag a training issue for GoogLeNet on ImageNet.")
table(7,"Table 2",[dict(method=m) for m in ["FP32","Mixed Prec","MuPPET current","MuPPET ideal"]],[
    (dict(model="AlexNet"),"1 1.03 1.27 1.48"),
    (dict(model="ResNet18"),"1 1.36 1.32 1.43"),
    (dict(model="GoogLeNet"),"1 1.24 1.25 1.84"),
],benchmark="ImageNet",metric="Estimated training speedup",hardware="RTX 2080 Ti",unit="×",direction="higher",
    notes="Section 4.3 uses a CUTLASS performance model.")
coverage("Tables 1 and 2 accuracy and estimated acceleration. Wall-clock durations and switching analysis omitted.")
