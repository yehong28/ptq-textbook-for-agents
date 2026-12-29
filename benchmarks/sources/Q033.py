# Diffusion bridges vector quantized variational autoencoders
table(8,"Table 2",[dict(metric="NLL"),dict(metric="FID"),dict(metric="Sampling time",unit="s/sample")],[
    (dict(method="PixelCNN (Oord et al., 2017)"),["1.00 (±0.05)","98","10.6s (±28ms)"]),
    (dict(method="Ours"),["0.94 (±0.02)","99","1.7s (±10ms)"]),
],benchmark="miniImageNet",model="VQ-VAE",split="validation",direction="lower",hardware="GTX TITAN Xp")
table(8,"Table 3",[dict(metric="NLL"),dict(metric="FID"),dict(metric="Sampling time",unit="s/sample")],[
    (dict(method="PixelCNN (Oord et al., 2017)"),["1.41 (±0.06)","109","0.21 (±0.8ms)"]),
    (dict(method="Ours"),["1.33 (±0.18)","104","0.05s (±0.5ms)"]),
    (dict(method="Ours end-to-end"),["1.59 (±0.27)","92","0.11s (±0.5ms)"]),
],benchmark="CIFAR10",model="VQ-VAE",split="validation",direction="lower",hardware="GTX TITAN Xp")
coverage("Tables 2 and 3 on vector-quantized image generation. Omits feature maps and qualitative comparisons.")
