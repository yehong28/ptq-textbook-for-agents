# ICLR | ax56hvx2w2

table(
    8, "Table 2",
    [
        {"benchmark": "Avoiding"},
        {"benchmark": "Aligning"},
        {"benchmark": "Pushing"},
        {"benchmark": "Sort-2"},
        {"benchmark": "Sort-4"},
        {"benchmark": "Sort-6"},
        {"benchmark": "Stack-1"},
        {"benchmark": "Stack-2"},
        {"benchmark": "Stack-3"},
    ],
    [
        ({"method": "BC-MLP","model": "BC-MLP"}, "66.6±51.2 70.8±5.2 52.2±16.5 44.4±6.9 5.8±4.8 1.6±1.4 3.0±2.2 0.0±0.0 0.0±0.0"),
        ({"method": "VAE-State","model": "VAE-State"}, "71.6±26.5 57.9±13.8 60.4±8.7 45.1±5.9 7.9±4.2 3.0±1.6 3.6±2.3 0.1±0.1 0.0±0.0"),
        ({"method": "BeT-MLP","model": "BeT-MLP"}, "66.5±13.6 50.7±8.1 42.0±4.9 31.7±7.0 0.3±0.1 0.0±0.0 10.2±5.9 0.3±0.1 0.0±0.0"),
        ({"method": "IBC","model": "IBC"}, "76.0±4.6 63.8±2.7 57.4±4.8 45.9±3.3 8.0±1.6 0.7±0.5 1.0±1.6 0.0±0.0 0.0±0.0"),
        ({"method": "DDPM-MLP","model": "DDPM-MLP"}, "63.7±5.5 76.3±3.9 56.9±4.7 46.0±3.9 3.2±0.9 0.0±0.0 24.4±16.1 4.2±4.5 0.1±0.1"),
        ({"method": "VAE-ACT","model": "VAE-ACT"}, "85.1±10.9 89.1±2.2 95.1±3.3 85.8±7.3 56.5±10.8 2.1±1.9 30.8±9.6 8.3±6.7 0.0±0.0"),
        ({"method": "BC-GPT","model": "BC-GPT"}, "83.3±40.8 83.3±4.3 85.5±5.4 80.0±4.0 7.5±6.3 0.7±0.3 24.1±5.5 2.5±1.6 0.0±0.0"),
        ({"method": "BeT","model": "BeT"}, "74.7±3.0 64.5±6.9 72.4±5.1 68.0±6.0 1.8±1.0 0.0±0.0 16.3±6.6 2.5±1.5 0.1±0.1"),
        ({"method": "DDPM-GPT","model": "DDPM-GPT"}, "92.7±2.2 83.9±2.0 84.7±5.0 85.4±1.3 33.7±8.4 0.5±0.3 89.5±1.3 70.8±3.1 12.0±1.8"),
        ({"method": "BESO","model": "BESO"}, "95.0±1.5 86.1±1.6 79.4±9.5 78.4±2.6 18.8±4.2 2.0±0.2 90.9±0.7 68.5±3.4 9.5±0.6"),
        ({"method": "DDPM-ACT","model": "DDPM-ACT"}, "89.9±0.6 84.9±2.3 92.0±2.7 88.2±2.3 30.0±6.0 0.0±0.0 63.4±4.9 30.0±5.3 9.6±2.1"),
        ({"method": "SMM (Ours)","model": "SMM (Ours)"}, "97.0±0.2 91.4±2.1 95.4±1.9 89.4±0.3 64.4±1.1 2.8±0.2 93.4±0.5 72.6±0.5 14.4±0.4"),
    ],
    metric="Success rate",
    protocol="D3IL, state observations, six seeds",
    direction="higher",
    unit="%",
)

table(
    9, "Table 3",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "Hist. L1","direction": "lower"},
        {"metric": "Precision","direction": "higher"},
        {"metric": "Recall","direction": "higher"},
    ],
    [
        ({"model": "Flow Matching","method": "Flow Matching","benchmark": "MNIST"}, "0.807 0.053 0.836 0.937"),
        ({"model": "VQ-VAE","method": "VQ-VAE","benchmark": "MNIST"}, "11.468 0.378 0.997 0.006"),
        ({"model": "FSQ-VAE","method": "FSQ-VAE","benchmark": "MNIST"}, "3.211 1.979 0.704 0.130"),
        ({"model": "RQ-VAE","method": "RQ-VAE","benchmark": "MNIST"}, "2.820 0.347 0.970 0.367"),
        ({"model": "SMM (Ours)","method": "SMM (Ours)","benchmark": "MNIST"}, "0.422 0.047 0.810 0.949"),
        ({"model": "Flow Matching","method": "Flow Matching","benchmark": "KMNIST"}, "2.636 0.106 0.731 0.796"),
        ({"model": "VQ-VAE","method": "VQ-VAE","benchmark": "KMNIST"}, "2.318 0.603 0.377 0.940"),
        ({"model": "FSQ-VAE","method": "FSQ-VAE","benchmark": "KMNIST"}, "6.243 1.965 0.950 0.133"),
        ({"model": "RQ-VAE","method": "RQ-VAE","benchmark": "KMNIST"}, "2.376 0.476 0.449 0.941"),
        ({"model": "SMM (Ours)","method": "SMM (Ours)","benchmark": "KMNIST"}, "1.693 0.182 0.643 0.810"),
        ({"model": "Flow Matching","method": "Flow Matching","benchmark": "EMNIST"}, "4.970 0.286 0.594 0.875"),
        ({"model": "VQ-VAE","method": "VQ-VAE","benchmark": "EMNIST"}, "1.620 0.601 0.522 0.953"),
        ({"model": "FSQ-VAE","method": "FSQ-VAE","benchmark": "EMNIST"}, "8.600 1.970 0.724 0.417"),
        ({"model": "RQ-VAE","method": "RQ-VAE","benchmark": "EMNIST"}, "1.593 0.497 0.876 0.703"),
        ({"model": "SMM (Ours)","method": "SMM (Ours)","benchmark": "EMNIST"}, "0.730 0.170 0.712 0.901"),
        ({"model": "Flow Matching","method": "Flow Matching","benchmark": "CIFAR-10"}, "0.546 0.131 0.719 0.390"),
        ({"model": "VQ-VAE","method": "VQ-VAE","benchmark": "CIFAR-10"}, "1.135 1.854 0.479 0.429"),
        ({"model": "FSQ-VAE","method": "FSQ-VAE","benchmark": "CIFAR-10"}, "0.315 1.845 0.338 0.627"),
        ({"model": "RQ-VAE","method": "RQ-VAE","benchmark": "CIFAR-10"}, "0.390 0.255 0.477 0.503"),
        ({"model": "SMM (Ours)","method": "SMM (Ours)","benchmark": "CIFAR-10"}, "0.163 0.191 0.421 0.543"),
    ],
    protocol="Pixel-space image generation",
)

coverage("Extracted Table 2 (p. 8), Table 3 (p. 9). State-observation control and pixel-space generation results. The toy distribution suite is excluded. Other tables, figures and appendix results remain outside this extraction.")
