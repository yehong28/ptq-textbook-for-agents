# Purifying Quantization-conditioned Backdoors via Layer-wise Activation Correction with Distribution Approximation
cols=[dict(format=f"{b}-bit",protocol=p) for b in [8,4] for p in ["CompArtifact","Qu-Anti-zation","PQBackdoor"]]
table(6,"Table 1",cols,[
    (dict(method="No defense"), "88.59 91.72 85.16 90.27 88.60 81.31"),
    (dict(method="FT"), "90.59 93.86 85.29 89.54 91.76 81.02"),
    (dict(method="FP"), "89.20 91.21 86.00 90.91 88.47 81.18"),
    (dict(method="MCR"), "91.80 92.33 85.34 88.31 88.51 82.69"),
    (dict(method="NAD"), "90.82 93.71 39.74 88.49 89.07 37.58"),
    (dict(method="I-BAU"), "90.77 92.62 83.48 88.00 86.56 77.02"),
    (dict(method="FT-SAM"), "92.81 93.59 81.93 92.68 92.23 78.77"),
    (dict(method="Ours"), "91.35 93.31 85.81 92.72 92.70 84.70"),
],model="ResNet-18",benchmark="CIFAR-10",metric="Benign accuracy",unit="%",direction="higher")
table(6,"Table 2",cols,[
    (dict(method="No defense"), "56.33 54.64 55.90 50.38 44.15 46.96"),
    (dict(method="FT"), "52.49 48.48 51.91 45.49 43.79 40.44"),
    (dict(method="FP"), "42.36 41.93 44.30 36.62 37.12 35.61"),
    (dict(method="MCR"), "58.36 57.05 59.62 54.57 53.76 54.19"),
    (dict(method="NAD"), "53.36 47.73 50.05 45.93 43.22 38.58"),
    (dict(method="I-BAU"), "42.24 43.27 41.18 37.05 36.79 36.63"),
    (dict(method="FT-SAM"), "52.53 53.06 53.69 47.51 47.11 48.52"),
    (dict(method="Ours"), "56.93 55.29 58.16 53.72 52.59 55.53"),
],model="ResNet-18",benchmark="Tiny-ImageNet",metric="Benign accuracy",unit="%",direction="higher")
coverage("Tables 1 and 2, benign accuracy under each defense. Omits attack success, composite scores, further defenses and ablations.")
