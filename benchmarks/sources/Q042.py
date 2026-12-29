# SQ-VAE: Variational Bayes on Discrete Representation with Self-annealed Stochastic Quantization
table(8,"Table 2",[dict(metric=m) for m in ["MSE ×10³","rFID","Generation FID","Neighbor-3 FID","Neighbor-5 FID","Neighbor-10 FID","Interpolation FID"]],[
    (dict(method="VAE",model="VAE"),["4.79 ± 0.01","40.3 ± 0.3","–","–","–","–","–"]),
    (dict(method="VQ-VAE (EMA)",model="VQ-VAE (EMA)"),["1.33 ± 0.41","18.5 ± 5.1","42.0 ± 11.5","31.9 ± 14.8","42.8 ± 20.7","70.7 ± 35.4","28.2 ± 6.4"]),
    (dict(method="VQ-VAE (EMA+code reset)",model="VQ-VAE (EMA+code reset)"),["1.62 ± 0.36","22.0 ± 5.9","51.8 ± 10.8","39.7 ± 12.0","52.7 ± 14.7","83.2 ± 20.4","32.6 ± 7.1"]),
    (dict(method="Quantization w/ fixed σ²q",model="SQ-VAE"),["1.09 ± 0.01","15.9 ± 0.1","38.2 ± 0.9","20.0 ± 0.4","26.4 ± 0.8","41.5 ± 2.1","18.6 ± 0.3"]),
    (dict(method="Gaussian SQ-VAE (I)",model="Gaussian SQ-VAE (I)"),["0.96 ± 0.01","14.8 ± 0.3","28.2 ± 0.9","17.8 ± 0.1","21.9 ± 0.1","33.1 ± 0.3","17.6 ± 0.6"]),
    (dict(method="Gaussian SQ-VAE (II)",model="Gaussian SQ-VAE (II)"),["0.98 ± 0.01","14.3 ± 0.2","27.7 ± 1.1","17.8 ± 0.2","22.2 ± 0.4","34.0 ± 0.9","17.6 ± 0.1"]),
    (dict(method="Gaussian SQ-VAE (III)",model="Gaussian SQ-VAE (III)"),["0.96 ± 0.00","13.9 ± 0.1","28.1 ± 0.3","17.3 ± 0.2","21.6 ± 0.3","33.5 ± 0.6","18.5 ± 0.4"]),
],benchmark="CelebA",direction="lower",notes="Discrete latent codebook (64, 512). Test-set reconstruction. PixelCNN prior for generation.")
coverage("Table 2 vector-quantized representations. Omits speech, segmentation and grayscale panels.")
