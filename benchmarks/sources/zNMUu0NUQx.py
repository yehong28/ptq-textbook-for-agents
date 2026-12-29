# PulseQuant: Propagation-Guided Subspace Correction for 4-Bit Video Diffusion Transformers
quality = [dict(metric=x, unit="%", direction="higher") for x in "IQ AQ MS DD BC SC Scene OC".split()]
fidelity = [dict(metric=x, direction="lower" if x=="LPIPS" else "higher", protocol="Paired with Dense BF16") for x in ["PSNR","SSIM","LPIPS"]]
table(6, "Table 1", quality[:3] + quality[4:] + fidelity, [
    (dict(method="Dense BF16",format="BF16"), "67.71 66.06 98.29 96.19 93.97 42.44 26.15 - - -"),
    (dict(method="SmoothQuant",weight_bits="4",activation_bits="6"), "59.83 58.12 98.12 94.77 91.14 30.96 24.20 14.78 0.464 0.499"),
    (dict(method="SVDQuant",weight_bits="4",activation_bits="6"), "63.68 63.57 97.83 95.20 92.62 35.61 25.42 15.36 0.513 0.433"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="6"), "63.60 63.68 97.78 95.03 92.70 38.08 25.73 14.86 0.503 0.447"),
    (dict(method="DVD-Quant",weight_bits="4",activation_bits="6"), "63.21 64.04 98.62 95.23 94.38 41.86 25.60 14.96 0.529 0.430"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="6"), "63.78 64.72 98.54 95.37 94.66 42.01 25.57 15.30 0.521 0.424"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="6"), "64.96 64.79 98.21 95.44 93.10 43.97 25.91 15.64 0.527 0.411"),
    (dict(method="SmoothQuant",weight_bits="4",activation_bits="4"), "55.24 47.60 94.35 94.56 85.76 11.77 19.76 14.38 0.392 0.561"),
    (dict(method="SVDQuant",weight_bits="4",activation_bits="4"), "62.36 59.61 96.94 94.76 90.19 20.09 24.32 15.27 0.479 0.465"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="4"), "58.02 50.23 95.23 94.59 86.03 15.19 20.99 14.30 0.401 0.547"),
    (dict(method="DVD-Quant",weight_bits="4",activation_bits="4"), "51.18 52.74 98.28 94.24 89.88 13.30 21.66 12.96 0.392 0.658"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="4"), "63.14 63.33 98.10 94.69 93.76 34.23 25.17 14.97 0.491 0.458"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="4"), "62.70 62.46 97.83 94.84 91.97 36.70 25.44 15.42 0.503 0.443"),
], model="Wan 2.1-1.3B", benchmark="VBench T2V", hardware="NVIDIA H200",notes="Simulated Q/DQ on targeted linear layers.")
table(6, "Table 1", quality[:3] + quality[4:] + fidelity, [
    (dict(method="Dense BF16",format="BF16"), "70.88 67.33 98.40 95.53 94.77 47.31 26.42 - - -"),
    (dict(method="SmoothQuant",weight_bits="4",activation_bits="6"), "70.40 66.15 98.12 94.80 94.01 46.29 26.21 13.71 0.402 0.464"),
    (dict(method="SVDQuant",weight_bits="4",activation_bits="6"), "70.33 66.05 98.50 95.33 95.04 50.07 26.17 13.81 0.401 0.469"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="6"), "70.40 65.97 97.94 94.91 93.60 43.53 26.20 13.51 0.392 0.495"),
    (dict(method="DVD-Quant",weight_bits="4",activation_bits="6"), "70.64 66.02 98.52 95.60 95.37 47.97 26.06 13.69 0.409 0.457"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="6"), "70.08 67.02 98.40 95.51 94.57 49.49 26.26 14.02 0.408 0.454"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="6"), "70.46 66.74 98.77 95.99 95.11 45.64 26.28 14.17 0.428 0.443"),
    (dict(method="SmoothQuant",weight_bits="4",activation_bits="4"), "69.35 65.72 98.04 94.34 93.49 40.77 25.35 13.60 0.386 0.497"),
    (dict(method="SVDQuant",weight_bits="4",activation_bits="4"), "69.19 65.76 97.53 94.57 94.74 46.75 25.83 13.80 0.392 0.495"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="4"), "69.42 64.59 97.74 93.30 92.59 36.92 25.80 13.12 0.353 0.561"),
    (dict(method="DVD-Quant",weight_bits="4",activation_bits="4"), "69.87 66.64 98.52 94.78 95.58 38.59 26.02 13.39 0.380 0.509"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="4"), "69.04 67.02 98.51 95.18 94.77 44.69 26.20 13.91 0.401 0.476"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="4"), "69.96 66.80 98.85 95.10 95.32 47.60 26.33 14.07 0.418 0.461"),
], model="Self Forcing", benchmark="VBench T2V", hardware="NVIDIA H200",notes="Simulated Q/DQ on targeted linear layers.")
table(7, "Table 2", quality + fidelity, [
    (dict(method="Dense BF16",format="BF16"), "67.14 67.12 98.48 66.67 96.69 94.36 39.46 26.46 - - -"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="6"), "67.25 66.23 98.58 56.94 96.30 94.10 41.72 26.31 15.89 0.545 0.378"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="6"), "67.18 67.14 98.60 62.50 96.44 95.01 37.86 26.22 16.93 0.585 0.325"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="6"), "67.22 67.34 98.73 61.11 96.56 95.21 42.81 26.52 16.90 0.579 0.331"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="4"), "59.41 58.36 98.13 30.56 95.00 91.59 25.29 23.60 13.27 0.415 0.567"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="4"), "66.55 67.31 98.53 55.56 95.71 94.44 43.60 26.17 16.25 0.554 0.360"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="4"), "66.93 67.50 98.59 55.56 95.46 94.61 43.68 26.28 16.70 0.565 0.349"),
], model="Wan 2.1-T2V 14B", benchmark="VBench T2V", hardware="NVIDIA H200",notes="Simulated Q/DQ on targeted linear layers.")
table(7, "Table 2", quality + fidelity, [
    (dict(method="Dense BF16",format="BF16"), "69.58 68.17 97.82 77.78 95.10 92.48 48.40 26.70 - - -"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="6"), "69.95 68.06 97.96 76.39 94.79 92.68 48.47 26.55 14.90 0.464 0.412"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="6"), "69.23 67.52 97.95 77.78 95.03 92.65 47.75 26.65 15.78 0.509 0.358"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="6"), "69.86 67.93 97.98 79.17 94.80 92.81 46.44 26.65 15.93 0.509 0.361"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="4"), "69.22 67.24 97.62 72.22 94.07 91.46 46.00 26.34 14.63 0.436 0.449"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="4"), "68.88 67.77 97.88 75.00 94.50 92.17 43.82 26.72 15.15 0.476 0.396"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="4"), "69.24 67.94 97.95 76.39 94.82 92.61 46.58 26.44 15.47 0.487 0.389"),
], model="Wan 2.2-T2V 27B", benchmark="VBench T2V", hardware="NVIDIA H200",notes="Simulated Q/DQ on targeted linear layers.")
table(7, "Table 2", quality + fidelity, [
    (dict(method="Dense BF16",format="BF16"), "68.57 65.38 99.01 75.00 96.08 92.55 47.60 26.64 - - -"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="6"), "67.25 65.54 98.54 61.11 96.05 93.94 41.06 25.67 12.72 0.376 0.569"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="6"), "68.35 66.20 98.97 76.39 95.54 93.27 45.64 26.54 14.04 0.420 0.499"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="6"), "68.51 66.67 98.98 75.00 95.47 92.50 49.56 26.26 14.26 0.430 0.496"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="4"), "59.93 53.94 97.82 43.06 95.08 91.10 20.35 22.99 12.57 0.349 0.646"),
    (dict(method="OrbitQuant",weight_bits="4",activation_bits="4"), "66.48 65.35 98.72 70.83 95.16 92.84 42.30 26.14 13.86 0.409 0.518"),
    (dict(method="PulseQuant",weight_bits="4",activation_bits="4"), "66.83 65.43 98.73 70.83 94.97 92.23 46.88 26.24 14.17 0.424 0.514"),
], model="MiniMax-H3 33B", benchmark="VBench T2V", hardware="NVIDIA H200",notes="Simulated Q/DQ on targeted linear layers.")
coverage("Tables 1–2. Includes BF16 and paired metrics for quantized methods. Ablations and deployment measurements excluded.")
