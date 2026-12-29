# Learning to Quantize for Training Vector-Quantized Networks
table(7,"Table 1",[dict(metric="MSE (10⁻³)",direction="lower"),dict(metric="Perplexity"),dict(metric="LPIPS",direction="lower")],[
    (dict(method="VQVAE",benchmark="CIFAR10"), "5.65 14.0 0.54"),
    (dict(method="l2",benchmark="CIFAR10"), "3.21 57.0 0.36"),
    (dict(method="LRU",benchmark="CIFAR10"), "4.07 109.8 0.43"),
    (dict(method="l2 + LRU",benchmark="CIFAR10"), "3.24 115.6 0.35"),
    (dict(method="SQVAE",benchmark="CIFAR10"), "3.36 769.3 0.39"),
    (dict(method="Gumbel-VQVAE",benchmark="CIFAR10"), "6.16 20.3 0.57"),
    (dict(method="Affine",benchmark="CIFAR10"), "5.15 69.5 0.51"),
    (dict(method="OPT",benchmark="CIFAR10"), "4.73 15.5 0.48"),
    (dict(method="Affine + OPT",benchmark="CIFAR10"), "4.00 79.3 0.43"),
    (dict(method="MQVAE",benchmark="CIFAR10"), "3.05 783.4 0.29"),
    (dict(method="VQVAE",benchmark="CelebA"), "10.02 16.2 0.27"),
    (dict(method="l2",benchmark="CelebA"), "6.49 188.7 0.18"),
    (dict(method="LRU",benchmark="CelebA"), "4.77 676.4 0.16"),
    (dict(method="l2 + LRU",benchmark="CelebA"), "4.93 861.7 0.15"),
    (dict(method="SQVAE",benchmark="CelebA"), "9.17 769.1 0.27"),
    (dict(method="Gumbel-VQVAE",benchmark="CelebA"), "7.34 96.7 0.23"),
    (dict(method="Affine",benchmark="CelebA"), "7.47 112.6 0.22"),
    (dict(method="OPT",benchmark="CelebA"), "7.78 30.5 0.23"),
    (dict(method="Affine + OPT",benchmark="CelebA"), "6.60 186.6 0.18"),
    (dict(method="MQVAE",benchmark="CelebA"), "3.10 877.8 0.14"),
],model="VQVAE reconstruction")
table(7,"Table 2",[{}],[
    (dict(method="MaskGIT"), "90.4"),
    (dict(method="l2"), "81.5"),
    (dict(method="LRU"), "79.7"),
    (dict(method="Affine + OPT"), "74.8"),
    (dict(method="MQVAE"), "70.5"),
],model="MaskGIT",benchmark="CelebA",metric="FID",direction="lower")
cols=[dict(metric="Utilization",unit="%",direction="higher"),dict(metric="rFID",direction="lower"),dict(metric="LPIPS",direction="lower")]
table(7,"Table 3",cols,[
    (dict(method="VQGAN†"), "2.3 5.25 0.12"),
    (dict(method="VQGAN-FC†"), "10.9 4.86 0.11"),
    (dict(method="VQGAN-EMA†"), "68.2 4.79 0.10"),
    (dict(method="VQGAN-LC"), "99.9 4.65 0.10"),
    (dict(method="MQGAN"), "100.0 4.25 0.08"),
],model="VQGAN reconstruction",benchmark="FFHQ")
table(7,"Table 4",cols,[
    (dict(method="VQGAN"), "1.4 3.74 0.17"),
    (dict(method="VQGAN-EMA"), "4.5 3.23 0.15"),
    (dict(method="VQGAN-FC"), "100.0 2.63 0.13"),
    (dict(method="FSQ"), "100.0 2.80 0.13"),
    (dict(method="LFQ"), "100.0 2.88 0.13"),
    (dict(method="VQGAN-LC"), "100.0 2.40 0.13"),
    (dict(method="SimVQ"), "100.0 2.24 0.13"),
    (dict(method="MQGAN"), "100.0 2.13 0.12"),
],model="VQGAN reconstruction",benchmark="ImageNet-1k 128×128")
table(7,"Table 5",[dict(metric="Utilization",unit="%",direction="higher"),dict(metric="FID",direction="lower")],[
    (dict(method="VQGAN-FC†"), "10.9 3.23"),
    (dict(method="VQGAN-EMA†"), "68.2 4.87"),
    (dict(method="VQGAN-LC"), "99.9 3.05"),
    (dict(method="MQGAN"), "99.9 2.87"),
],model="VQGAN generation",benchmark="FFHQ")
coverage("Tables 1–5 reconstruction and generation. Omits optimization ablation and resource use.")
