# SFC: Achieve Accurate Fast Convolution under Low-precision Arithmetic
table(8,"Table 2",[dict(metric="Top-1"),dict(metric="Δ")],[
    (dict(model="Resnet18",method="Channel Balancing Wino(4×4, 3×3)",format="8 bits"), "67.54 -2.22"),
    (dict(model="Resnet18",method="Full Quant. Wino(4×4, 3×3)",format="8 bits"), "68.16 -1.60"),
    (dict(model="Resnet18",method="Full Quant. Wino(4×4, 3×3)",format="6 bits"), "64.34 -5.42"),
    (dict(model="Resnet18",method="Ours SFC6(7×7, 3×3)",format="8 bits"), "69.59 -0.17"),
    (dict(model="Resnet18",method="Ours SFC6(7×7, 3×3)",format="6 bits"), "68.80 -0.96"),
    (dict(model="Resnet34",method="Channel Balancing Wino(4×4, 3×3)",format="8 bits"), "71.86 -1.44"),
    (dict(model="Resnet34",method="Full Quant. Wino(4×4, 3×3)",format="8 bits"), "71.75 -1.55"),
    (dict(model="Resnet34",method="Full Quant. Wino(4×4, 3×3)",format="6 bits"), "68.80 -4.50"),
    (dict(model="Resnet34",method="Ours SFC6(7×7, 3×3)",format="8 bits"), "73.14 -0.16"),
    (dict(model="Resnet34",method="Ours SFC6(7×7, 3×3)",format="6 bits"), "72.40 -0.90"),
    (dict(model="Resnet50",method="Channel Balancing Wino(4×4, 3×3)",format="8 bits"), "75.84 -0.29"),
    (dict(model="Resnet50",method="Full Quant. Wino(4×4, 3×3)",format="8 bits"), "75.74 -0.40"),
    (dict(model="Resnet50",method="Full Quant. Wino(4×4, 3×3)",format="6 bits"), "74.75 -1.39"),
    (dict(model="Resnet50",method="Ours SFC6(7×7, 3×3)",format="8 bits"), "76.02 -0.12"),
    (dict(model="Resnet50",method="Ours SFC6(7×7, 3×3)",format="6 bits"), "75.54 -0.60"),
],benchmark="ImageNet",direction="higher",training="Post-training quantization")
table(9,"Table 4",[dict(metric="Accuracy")],[
    (dict(method="SFC-6(7×7, 3×3)",protocol="Activation Tensor, filter Channel"), "69.18"),
    (dict(method="SFC-6(7×7, 3×3)",protocol="Activation Freq., filter Channel"), "69.54"),
    (dict(method="SFC-6(7×7, 3×3)",protocol="Activation Freq., filter Freq."), "69.55"),
    (dict(method="SFC-6(7×7, 3×3)",protocol="Activation Freq., filter Channel+Freq."), "69.58"),
    (dict(method="Wino(4×4, 3×3)",protocol="Activation Tensor, filter Channel"), "57.40"),
    (dict(method="Wino(4×4, 3×3)",protocol="Activation Freq., filter Channel+Freq."), "67.62"),
],model="ResNet-18",benchmark="ImageNet",format="int8",direction="higher")
table(9,"Table 5",[dict(format=f"int{x}") for x in [8,6,4]],[
    (dict(protocol="A: Tensor, W:Channel"), "69.18 65.42 17.81"),
    (dict(protocol="A: Freq., W:Channel"), "69.54 68.34 31.10"),
    (dict(protocol="A: Freq., W:Freq.+Channel"), "69.58 68.83 55.82"),
],method="SFC(7×7, 3×3)",model="ResNet-18",benchmark="ImageNet",metric="Accuracy",direction="higher")
coverage("Tables 2, 4 and 5. Omits algorithm properties, synthesis and plots.")
