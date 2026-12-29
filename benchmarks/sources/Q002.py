# Same, Same But Different: Recovering Neural Network Quantization Error Through Weight Factorization
table(8,"Table 1",[dict(method="Original",metric="Top-1 accuracy",direction="higher",weight_bits=None,activation_bits=None)] +
      [dict(method=m) for m in ["No Equal","One Step Equal","Two Steps Equal"]],[
    (dict(model="ResNet-V1-50",protocol="Weights and activations"), "75.2 0.25 0.38 0.25"),
    (dict(model="ResNet-V1-152",protocol="Weights and activations"), "76.8 1.27 0.80 0.78"),
    (dict(model="Inception-V3",protocol="Weights and activations"), "77.9 0.66 0.47 0.35"),
    (dict(model="Inception-V1",protocol="Weights and activations"), "69.8 2.23 0.41 0.39"),
    (dict(model="DenseNet-121",protocol="Weights and activations"), "74.3 5.78 0.42 0.35"),
    (dict(model="ResNet-V1-152",protocol="Weights only"), "76.8 0.23 0.19 0.16"),
    (dict(model="Inception-V3",protocol="Weights only"), "77.9 0.55 0.36 0.32"),
    (dict(model="ResNet-V1-152",protocol="Activations only"), "76.8 0.98 0.66 0.62"),
    (dict(model="Inception-V3",protocol="Activations only"), "77.9 0.09 0.03 0.05"),
],benchmark="ImageNet",split="validation",metric="Top-1 degradation",direction="lower",unit="%",notes="Quantized tensors use 8 bits and biases use 16 bits.")
table(8,"Table 2",[dict(method=m) for m in ["No Equal","One Step Equal","Two Steps Equal","Bias Only","Equal + Bias"]],[
    (dict(model="MobileNet V1-1.0"), "7.89 6.12 3.2 1.3 0.95"),
    (dict(model="MobileNet V2-1.0"), "42.68 4.07 2.1 1.5 0.61"),
    (dict(model="MobileNet V2-1.4"), "8.06 6.21 1.9 1.4 0.55"),
],benchmark="ImageNet",split="validation",metric="Top-1 degradation",unit="%",direction="lower")
coverage("Both main tables, with degradation relative to original accuracy kept separate from absolute scores.")
