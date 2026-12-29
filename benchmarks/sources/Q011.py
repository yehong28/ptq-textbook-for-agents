# Moniqua: Modulo Quantized Communication in Decentralized SGD
methods = [dict(method=m) for m in ["DCD-PSGD","ECD-PSGD","ChocoSGD","DeepSqueeze","Moniqua"]]
table(8,"Table 2",methods,[
    (dict(model="ResNet20",protocol="1-bit communication budget"),["diverge","diverge","90.88 ± 0.13","90.02 ± 0.22","91.08 ± 0.19"]),
    (dict(model="ResNet20",protocol="2-bit communication budget"),["diverge","36.32 ± 2.46","91.09 ± 0.09","91.12 ± 0.11","91.13 ± 0.12"]),
    (dict(model="ResNet110",protocol="1-bit communication budget"),["diverge","diverge","91.24 ± 0.21","91.80 ± 0.27","92.97 ± 0.23"]),
    (dict(model="ResNet110",protocol="2-bit communication budget"),["diverge","diverge","93.43 ± 0.12","92.96 ± 0.17","93.47 ± 0.18"]),
],benchmark="CIFAR10",split="test",metric="accuracy",direction="higher",unit="%")
table(8,"Table 2",methods,[
    (dict(model="ResNet20"), "16.48 16.48 16.48 8.24 0"),
    (dict(model="ResNet110"), "103.68 103.68 103.68 51.84 0"),
],benchmark="CIFAR10",metric="Extra memory vs full precision D-PSGD",direction="lower",unit="MB")
coverage("Table 2 accuracy and memory, retaining divergence reports. Table 1 is theoretical.")
