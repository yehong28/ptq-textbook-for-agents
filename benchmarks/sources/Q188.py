# Q188  ArcVQ-VAE: A Spherical Vector Quantization Framework with ArcCosine Additive Margin

table(7, "Table 1", [
    {"metric":"ℓ1 loss","direction":"lower"},
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"rFID","direction":"lower"},
], [
    ({"method":"VQ-VAE","model":"VQ-VAE","benchmark":"MNIST"}, "0.0207 26.48 0.9777 0.0282 3.43"),
    ({"method":"HVQ-VAE","model":"HVQ-VAE","benchmark":"MNIST"}, "0.0202 26.90 0.9790 0.0270 3.17"),
    ({"method":"SQ-VAE","model":"SQ-VAE","benchmark":"MNIST"}, "0.0197 27.49 0.9819 0.0256 3.05"),
    ({"method":"CVQ-VAE","model":"CVQ-VAE","benchmark":"MNIST"}, "0.0180 27.87 0.9833 0.0222 1.80"),
    ({"method":"ArcVQ-VAE","model":"ArcVQ-VAE","benchmark":"MNIST"}, "0.0178 28.01 0.9840 0.0217 1.68"),
    ({"method":"VQ-VAE","model":"VQ-VAE","benchmark":"CIFAR10"}, "0.0527 23.32 0.8595 0.2504 39.67"),
    ({"method":"HVQ-VAE","model":"HVQ-VAE","benchmark":"CIFAR10"}, "0.0533 23.22 0.8553 0.2553 41.08"),
    ({"method":"SQ-VAE","model":"SQ-VAE","benchmark":"CIFAR10"}, "0.0482 24.07 0.8779 0.2333 37.92"),
    ({"method":"CVQ-VAE","model":"CVQ-VAE","benchmark":"CIFAR10"}, "0.0448 24.72 0.8978 0.1883 24.73"),
    ({"method":"ArcVQ-VAE","model":"ArcVQ-VAE","benchmark":"CIFAR10"}, "0.0445 24.78 0.8989 0.1857 26.91"),
],
    split="validation")

table(7, "Table 2", [
    {"metric":"Usage","direction":"higher","unit":"%"},
    {"metric":"rFID","direction":"lower"},
], [
    ({"method":"VQGAN","model":"VQGAN","protocol":"S = 16², K = 1024"}, "44 7.94"),
    ({"method":"VQGAN-FC","model":"VQGAN-FC","protocol":"S = 16², K = 16384"}, "11.2 4.29"),
    ({"method":"VQGAN-EMA","model":"VQGAN-EMA","protocol":"S = 16², K = 16834"}, "83.2 3.41"),
    ({"method":"Vit-VQGAN","model":"Vit-VQGAN","protocol":"S = 32², K = 8192"}, "96 1.28"),
    ({"method":"RQ-VAE","model":"RQ-VAE","protocol":"S = 8² × 16, K = 2048"}, "- 1.83"),
    ({"method":"MoVQ","model":"MoVQ","protocol":"S = 16² × 4, K = 1024"}, "63 1.12"),
    ({"method":"SeQ-GAN","model":"SeQ-GAN","protocol":"S = 16², K = 1024"}, "100 1.99"),
    ({"method":"CVQ-VAE","model":"CVQ-VAE","protocol":"S = 16², K = 1024"}, "100 1.57"),
    ({"method":"CVQ-VAE","model":"CVQ-VAE","protocol":"S = 16² × 4, K = 1024"}, "100 1.20"),
    ({"method":"DF-VQGAN","model":"DF-VQGAN","protocol":"S = 32², K = 8192"}, "- 1.38"),
    ({"method":"VQGAN-LC","model":"VQGAN-LC","protocol":"S = 32², K = 100000"}, "99 1.29"),
    ({"method":"ArcVQ-VAE","model":"ArcVQ-VAE","protocol":"S = 16², K = 1024"}, "99 1.63"),
    ({"method":"ArcVQ-VAE","model":"ArcVQ-VAE","protocol":"S = 32², K = 1024"}, "88 0.95"),
],
    benchmark="ImageNet-1K",
    split="validation")

table(7, "Table 3", [
    {"metric":"FID","direction":"lower"},
    {"metric":"IS","direction":"higher"},
    {"metric":"Prec","direction":"higher"},
    {"metric":"rec","direction":"higher"},
], [
    ({"method":"VQGAN-FC (LDM)","model":"VQGAN-FC (LDM)","protocol":"K = 16384"}, "9.78 - - -"),
    ({"method":"VQGAN-EMA (LDM)","model":"VQGAN-EMA (LDM)","protocol":"K = 16384"}, "9.13 - - -"),
    ({"method":"VQGAN-LC (LDM)","model":"VQGAN-LC (LDM)","protocol":"K = 100000"}, "8.36 191.5 0.71 0.49"),
    ({"method":"RQVAE (RQ-Transformer)","model":"RQVAE (RQ-Transformer)","protocol":"K = 16384"}, "7.55 134.0 - -"),
    ({"method":"MoVQ (MaskGIT)","model":"MoVQ (MaskGIT)","protocol":"K = 1024"}, "7.13 138.3 0.75 0.57"),
    ({"method":"CVQ-VAE (LDM)","model":"CVQ-VAE (LDM)","protocol":"K = 1024"}, "6.87 - - -"),
    ({"method":"ArcVQ-VAE (LDM)","model":"ArcVQ-VAE (LDM)","protocol":"K = 1024"}, "6.79 172.3 0.75 0.52"),
],
    benchmark="ImageNet-1K")

coverage("Tables 1–3 include reconstruction and generation results at the listed codebook sizes. Tables 4–6 hyperparameter and component ablations are omitted.")
