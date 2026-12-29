# Flexible Residual Binarization for Image Super-Resolution
cols=[dict(benchmark=b,metric=m) for b in ["Set5","Set14","B100","Urban100","Manga109"] for m in ["PSNR","SSIM"]]
table(6,"Table 1",cols,[
    (dict(method="Bicubic",protocol="Scale ×2",model="Bicubic"), "33.66 0.9299 30.24 0.8688 29.56 0.8431 26.88 0.8403 30.80 0.9339"),
    (dict(method="SRResNet",protocol="Scale ×2",weight_bits="32",activation_bits="32"), "38.00 0.9605 33.59 0.9171 32.19 0.8997 32.11 0.9282 38.56 0.9770"),
    (dict(method="BNN",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "32.25 0.9118 29.25 0.8406 28.68 0.8104 25.96 0.8088 29.16 0.9127"),
    (dict(method="DoReFa",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "36.76 0.9550 32.44 0.9072 31.31 0.8883 29.26 0.8945 35.81 0.9682"),
    (dict(method="Bi-Real",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "32.32 0.9123 29.47 0.8424 28.74 0.8111 26.35 0.8161 29.64 0.9167"),
    (dict(method="IRNet",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.27 0.9579 32.92 0.9115 31.76 0.8941 30.63 0.9122 36.77 0.9724"),
    (dict(method="BAM",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.21 0.9560 32.74 0.9100 31.60 0.8910 30.20 0.9060 N/A N/A"),
    (dict(method="BTM",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.22 0.9575 32.93 0.9118 31.77 0.8945 30.79 0.9146 36.76 0.9724"),
    (dict(method="ReActNet",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.26 0.9579 32.97 0.9124 31.81 0.8954 30.85 0.9156 36.92 0.9728"),
    (dict(method="BBCU-L",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.58 0.9590 33.18 0.9143 31.91 0.8962 31.12 0.9179 37.50 0.9746"),
    (dict(method="FRBC (ours)",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.71 0.9595 33.22 0.9141 31.95 0.8968 31.15 0.9184 37.90 0.9755"),
    (dict(method="FRBC+ (ours)",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.85 0.9600 33.32 0.9154 32.02 0.8977 31.29 0.9198 38.23 0.9762"),
    (dict(method="Bicubic",protocol="Scale ×4",model="Bicubic"), "28.42 0.8104 26.00 0.7027 25.96 0.6675 23.14 0.6577 24.89 0.7866"),
    (dict(method="SRResNet",protocol="Scale ×4",weight_bits="32",activation_bits="32"), "32.16 0.8951 28.60 0.7822 27.58 0.7364 26.11 0.7870 30.46 0.9089"),
    (dict(method="BNN",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "27.56 0.7896 25.51 0.6820 25.54 0.6466 22.68 0.6352 24.19 0.7670"),
    (dict(method="DoReFa",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "30.33 0.8601 27.40 0.7526 26.83 0.7104 24.29 0.7175 27.00 0.8470"),
    (dict(method="Bi-Real",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "27.75 0.7935 25.79 0.6879 25.59 0.6478 22.91 0.6450 24.57 0.7752"),
    (dict(method="IRNet",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.38 0.8835 28.08 0.7679 27.24 0.7227 25.21 0.7536 28.97 0.8863"),
    (dict(method="BAM",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.24 0.8780 27.97 0.7650 27.15 0.7190 24.95 0.7450 N/A N/A"),
    (dict(method="BTM",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.43 0.8850 28.16 0.7706 27.29 0.7256 25.34 0.7605 29.19 0.8912"),
    (dict(method="ReActNet",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.54 0.8859 28.19 0.7705 27.31 0.7252 25.35 0.7603 29.25 0.8912"),
    (dict(method="BBCU-L",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.79 0.8905 28.38 0.7762 27.41 0.7303 25.62 0.7696 29.69 0.8992"),
    (dict(method="FRBC (ours)",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.83 0.8906 28.39 0.7763 27.41 0.7303 25.61 0.7693 29.71 0.8989"),
    (dict(method="FRBC+ (ours)",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.99 0.8927 28.48 0.7781 27.47 0.7319 25.73 0.7722 29.96 0.9018"),
],model="SRResNet",direction="higher",notes="Plus variants use self-ensemble.")
table(7,"Table 2",cols,[
    (dict(method="SwinIR S",protocol="Scale ×2",weight_bits="32",activation_bits="32"), "38.14 0.9611 33.86 0.9206 32.31 0.9012 32.76 0.9340 39.12 0.9783"),
    (dict(method="FRBT (ours)",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.69 0.9594 33.24 0.9148 31.96 0.8968 31.13 0.9184 37.90 0.9753"),
    (dict(method="FRBT+ (ours)",protocol="Scale ×2",weight_bits="1",activation_bits="1"), "37.82 0.9598 33.32 0.9156 32.02 0.8976 31.26 0.9197 38.23 0.9762"),
    (dict(method="SwinIR S",protocol="Scale ×4",weight_bits="32",activation_bits="32"), "32.44 0.8976 28.77 0.7858 27.69 0.7406 26.47 0.7980 30.92 0.9151"),
    (dict(method="FRBT (ours)",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.79 0.8896 28.35 0.7757 27.41 0.7306 25.55 0.7681 29.68 0.8988"),
    (dict(method="FRBT+ (ours)",protocol="Scale ×4",weight_bits="1",activation_bits="1"), "31.92 0.8913 28.43 0.7774 27.47 0.7320 25.65 0.7704 29.92 0.9016"),
],model="SwinIR S",direction="higher",notes="Plus variants use self-ensemble.")
coverage("CNN and Transformer image super-resolution in Tables 1 and 2. Omits compression measurements and ablations.")
