# PACT (2018)
cols = [dict(method="FullPrec")]
cols += [dict(method=m, weight_bits=b, activation_bits=b, mixed_precision="First and last layers unquantized")
         for m in ["DoReFa", "PACT"] for b in ["2", "3", "4", "5"]]
table(9, "Table 1", cols, [
    (dict(model="ResNet20", benchmark="CIFAR10"), "0.916 0.882 0.899 0.905 0.904 0.897 0.911 0.913 0.917"),
    (dict(model="SVHN", benchmark="SVHN"), "0.978 0.976 0.976 0.975 0.975 0.977 0.978 0.978 0.979"),
    (dict(model="AlexNet", benchmark="ImageNet"), "0.551 0.536 0.550 0.549 0.549 0.550 0.556 0.557 0.557"),
    (dict(model="ResNet18", benchmark="ImageNet"), "0.702 0.626 0.675 0.681 0.684 0.644 0.681 0.692 0.698"),
    (dict(model="ResNet50", benchmark="ImageNet"), "0.769 0.671 0.699 0.714 0.714 0.722 0.753 0.765 0.767"),
], metric="top-1 accuracy", direction="higher", training="From scratch")
coverage("Main-body Table 1. CNN and dataset pairings follow pages 5–6. Both methods quantize weights with DoReFa. The PACT rows use PACT for activations. Accuracy is in fractions as printed. Excludes figures and appendix experiments.")
