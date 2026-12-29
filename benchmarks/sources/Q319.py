# Q319  MoVQ: Modulating Quantized Vectors for High-Fidelity Image Generation

table(6, "Table 1", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"rFID","direction":"lower"},
], [
    ({"method":"VQGAN [11]","model":"VQGAN [11]","benchmark":"FFHQ","protocol":"Latent 16×16, Num Z 1024"}, "22.24 0.6641 0.1175 4.42"),
    ({"method":"ViT-VQGAN [45]","model":"ViT-VQGAN [45]","benchmark":"FFHQ","protocol":"Latent 32×32, Num Z 8192"}, "- - - 3.13"),
    ({"method":"RQ-VAE [24]","model":"RQ-VAE [24]","benchmark":"FFHQ","protocol":"Latent 8×8×4, Num Z 2048"}, "22.99 0.6700 0.1302 7.04"),
    ({"method":"RQ-VAE [24]∗","model":"RQ-VAE [24]∗","benchmark":"FFHQ","protocol":"Latent 16×16×4, Num Z 2048"}, "24.53 0.7602 0.0895 3.88"),
    ({"method":"Mo-VQGAN (Ours)","model":"Mo-VQGAN (Ours)","benchmark":"FFHQ","protocol":"Latent 16×16×4, Num Z 1024"}, "26.72 0.8212 0.0585 2.26"),
    ({"method":"VQGAN [11]","model":"VQGAN [11]","benchmark":"ImageNet","protocol":"Latent 16×16, Num Z 1024"}, "19.47 0.5214 0.1950 6.25"),
    ({"method":"VQGAN [11]","model":"VQGAN [11]","benchmark":"ImageNet","protocol":"Latent 16×16, Num Z 16384"}, "19.93 0.5424 0.1766 3.64"),
    ({"method":"ViT-VQGAN [45]","model":"ViT-VQGAN [45]","benchmark":"ImageNet","protocol":"Latent 32×32, Num Z 8192"}, "- - - 1.28"),
    ({"method":"RQ-VAE [24]","model":"RQ-VAE [24]","benchmark":"ImageNet","protocol":"Latent 8×8×16, Num Z 16384"}, "- - - 1.83"),
    ({"method":"Mo-VQGAN (Ours)","model":"Mo-VQGAN (Ours)","benchmark":"ImageNet","protocol":"Latent 16×16×4, Num Z 1024"}, "22.42 0.6731 0.1132 1.12"),
],
    split="validation")

coverage("Table 1 includes both validation sets and all reconstruction metrics. Generation and appendix tables are omitted.")
