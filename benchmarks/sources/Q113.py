# PARQ: Piecewise-Affine Regularized Quantization
methods=[dict(method=m) for m in ["STE","BinaryRelax","PARQ"]]
table(7,"Table 1",[dict(method="FP")],[
    (dict(model="ResNet-20"), "91.82"),
    (dict(model="ResNet-56"), "93.08"),
],benchmark="CIFAR-10",metric="Test accuracy",direction="higher",unit="%")
table(7,"Table 1",methods,[
    (dict(model="ResNet-20",weight_bits="1"),["89.56 ±0.18","89.98 ±0.13","90.48 ±0.26"]),
    (dict(model="ResNet-20",weight_bits="T"),["90.94 ±0.15","91.25 ±0.07","91.45 ±0.11"]),
    (dict(model="ResNet-20",weight_bits="2"),["91.22 ±0.15","91.57 ±0.06","91.71 ±0.03"]),
    (dict(model="ResNet-20",weight_bits="3"),["91.84 ±0.22","91.77 ±0.05","91.97 ±0.04"]),
    (dict(model="ResNet-20",weight_bits="4"),["91.93 ±0.04","91.92 ±0.16","91.93 ±0.05"]),
    (dict(model="ResNet-56",weight_bits="1"),["91.55 ±0.33","91.75 ±0.37","91.47 ±0.35"]),
    (dict(model="ResNet-56",weight_bits="T"),["92.42 ±0.09","92.34 ±0.23","92.97 ±0.15"]),
    (dict(model="ResNet-56",weight_bits="2"),["92.72 ±0.27","92.30 ±0.40","92.77 ±0.10"]),
    (dict(model="ResNet-56",weight_bits="3"),["92.73 ±0.44","92.86 ±0.40","92.86 ±0.25"]),
    (dict(model="ResNet-56",weight_bits="4"),["92.34 ±0.23","92.59 ±0.10","92.78 ±0.30"]),
],benchmark="CIFAR-10",metric="Test accuracy",direction="higher",unit="%",notes="Three seeds, mean and standard deviation. T is ternary.")
table(8,"Table 2",[dict(method="FP")],[
    (dict(model="ResNet-50"), "75.60"),
],benchmark="ImageNet",metric="Test accuracy",direction="higher",unit="%")
table(8,"Table 2",methods,[
    (dict(model="ResNet-50",weight_bits="1"),["66.17 ±0.04","66.14 ±0.28","66.71 ±0.13"]),
    (dict(model="ResNet-50",weight_bits="T"),["70.94 ±0.19","71.59 ±0.11","71.45 ±0.11"]),
    (dict(model="ResNet-50",weight_bits="2"),["72.38 ±0.10","72.64 ±0.17","72.71 ±0.19"]),
    (dict(model="ResNet-50",weight_bits="3"),["73.58 ±0.09","74.02 ±0.09","73.94 ±0.10"]),
    (dict(model="ResNet-50",weight_bits="4"),["74.52 ±0.04","74.58 ±0.04","74.83 ±0.19"]),
],benchmark="ImageNet",metric="Test accuracy",direction="higher",unit="%",notes="Three seeds, mean and standard deviation. T is ternary.")
table(8,"Table 3",[dict(method="FP")],[
    (dict(model="DeiT-Ti"), "71.91"),
    (dict(model="DeiT-S"), "79.80"),
    (dict(model="DeiT-B"), "81.73"),
],benchmark="ImageNet",metric="Test accuracy",direction="higher",unit="%")
table(8,"Table 3",methods,[
    (dict(model="DeiT-Ti",weight_bits="1"),["51.62 ±0.18","52.62 ±0.03","55.43 ±0.23"]),
    (dict(model="DeiT-Ti",weight_bits="T"),["61.43 ±0.08","62.18 ±0.11","62.32 ±0.28"]),
    (dict(model="DeiT-Ti",weight_bits="2"),["64.81 ±0.15","65.20 ±0.04","66.60 ±0.18"]),
    (dict(model="DeiT-Ti",weight_bits="3"),["69.02 ±0.11","69.26 ±0.03","69.60 ±0.22"]),
    (dict(model="DeiT-Ti",weight_bits="4"),["70.95 ±0.11","71.06 ±0.09","71.21 ±0.11"]),
    (dict(model="DeiT-S",weight_bits="1"),["70.07 ±0.03","70.69 ±0.07","73.40 ±0.19"]),
    (dict(model="DeiT-S",weight_bits="T"),["75.83 ±0.06","76.02 ±0.03","76.74 ±0.06"]),
    (dict(model="DeiT-S",weight_bits="2"),["77.40 ±0.01","77.43 ±0.04","77.94 ±0.04"]),
    (dict(model="DeiT-S",weight_bits="3"),["79.02 ±0.14","79.11 ±0.07","79.04 ±0.04"]),
    (dict(model="DeiT-S",weight_bits="4"),["79.57 ±0.04","79.55 ±0.12","79.61 ±0.04"]),
    (dict(model="DeiT-B",weight_bits="1"),["78.79 ±0.03","79.02 ±0.03","79.35 ±0.04"]),
    (dict(model="DeiT-B",weight_bits="T"),["80.50 ±0.01","80.61 ±0.08","80.62 ±0.01"]),
    (dict(model="DeiT-B",weight_bits="2"),["80.73 ±0.17","80.81 ±0.14","80.97 ±0.20"]),
    (dict(model="DeiT-B",weight_bits="3"),["80.54 ±0.20","80.94 ±0.05","81.49 ±0.13"]),
    (dict(model="DeiT-B",weight_bits="4"),["80.45 ±0.10","80.76 ±0.12","81.60 ±0.12"]),
],benchmark="ImageNet",metric="Test accuracy",direction="higher",unit="%",notes="Three seeds, mean and standard deviation. T is ternary.")
coverage("Tables 1–3 with full precision reference and all quantized rows. Omits training plots.")
