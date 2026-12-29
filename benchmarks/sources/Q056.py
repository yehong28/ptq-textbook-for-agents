# Vector Quantized Wasserstein Auto-Encoder
table(7,"Table 1",[dict(metric=m,direction=d) for m,d in [("SSIM","higher"),("PSNR","higher"),("LPIPS","lower"),("rFID","lower"),("Perplexity","higher")]],[
    (dict(method="VQ-VAE",model="VQ-VAE",benchmark="CIFAR10",protocol="Latent size 8 × 8"), "0.70 23.14 0.35 77.3 69.8"),
    (dict(method="SQ-VAE",model="SQ-VAE",benchmark="CIFAR10",protocol="Latent size 8 × 8"), "0.80 26.11 0.23 55.4 434.8"),
    (dict(method="VQ-WAE",model="VQ-WAE",benchmark="CIFAR10",protocol="Latent size 8 × 8"), "0.80 25.93 0.23 54.3 497.3"),
    (dict(method="VQ-VAE",model="VQ-VAE",benchmark="MNIST",protocol="Latent size 8 × 8"), "0.98 33.37 0.02 4.8 47.2"),
    (dict(method="SQ-VAE",model="SQ-VAE",benchmark="MNIST",protocol="Latent size 8 × 8"), "0.99 36.25 0.01 3.2 301.8"),
    (dict(method="VQ-WAE",model="VQ-WAE",benchmark="MNIST",protocol="Latent size 8 × 8"), "0.99 35.71 0.01 2.33 508.4"),
    (dict(method="VQ-VAE",model="VQ-VAE",benchmark="SVHN",protocol="Latent size 8 × 8"), "0.88 26.94 0.17 38.5 114.6"),
    (dict(method="SQ-VAE",model="SQ-VAE",benchmark="SVHN",protocol="Latent size 8 × 8"), "0.96 35.37 0.06 24.8 389.8"),
    (dict(method="VQ-WAE",model="VQ-WAE",benchmark="SVHN",protocol="Latent size 8 × 8"), "0.96 34.62 0.07 23.4 485.1"),
    (dict(method="VQ-VAE",model="VQ-VAE",benchmark="CELEBA",protocol="Latent size 16 × 16"), "0.82 27.48 0.19 19.4 48.9"),
    (dict(method="SQ-VAE",model="SQ-VAE",benchmark="CELEBA",protocol="Latent size 16 × 16"), "0.89 31.05 0.12 14.8 427.8"),
    (dict(method="VQ-WAE",model="VQ-WAE",benchmark="CELEBA",protocol="Latent size 16 × 16"), "0.89 30.60 0.11 12.2 503.0"),
    (dict(method="VQ-GAN",model="VQ-GAN",benchmark="FFHQ",protocol="Latent size 16 × 16"), "0.6641 22.24 0.1175 4.42 423"),
    (dict(method="VQ-WAE",model="VQ-WAE",benchmark="FFHQ",protocol="Latent size 16 × 16"), "0.6648 22.45 0.1245 4.20 1022"),
],notes="Reconstruction with vector-quantized latent spaces.")
coverage("Table 1 across all five datasets. Omits codebook ablations and downstream classification.")
