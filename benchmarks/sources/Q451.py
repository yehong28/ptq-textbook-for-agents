# Q451 | FPSAttention: Training-Aware FP8 and Sparsity Co-Design for Fast Video Diffusion

table(
    8, "Table 2",
    [
        {"metric": "PSNR","direction": "higher","protocol": "480p"},
        {"metric": "SSIM","direction": "higher","protocol": "480p"},
        {"metric": "LPIPS","direction": "lower","protocol": "480p"},
        {"metric": "ImageQual","direction": "higher","protocol": "480p"},
        {"metric": "SubConsist","direction": "higher","protocol": "480p"},
        {"metric": "FLOPS","direction": "lower","unit": "PFLOPS","protocol": "480p"},
        {"metric": "Latency","direction": "lower","unit": "s","protocol": "480p"},
        {"metric": "Speedup","direction": "higher","unit": "×","protocol": "480p"},
        {"metric": "Speedup","direction": "higher","unit": "×","protocol": "720p"},
    ],
    [
        ({"method": "Baseline","model": "Wan2.1-1.3B"}, "- - - 0.6708 0.9536 77.52 271 1.00 -"),
        ({"method": "SageAttention","model": "Wan2.1-1.3B"}, "20.18990 0.78241 0.18811 0.6699 0.9453 37.61 141 1.91 -"),
        ({"method": "SpargeAtten","model": "Wan2.1-1.3B"}, "17.72979 0.72628 0.26183 0.6541 0.8982 43.15 205 1.32 -"),
        ({"method": "SparseVideoGen","model": "Wan2.1-1.3B"}, "19.51276 0.78891 0.20513 0.6729 0.9292 30.67 152 1.78 -"),
        ({"method": "STA","model": "Wan2.1-1.3B"}, "18.78546 0.76335 0.23187 0.6626 0.8992 31.78 143 1.89 -"),
        ({"method": "Ours Quant","model": "Wan2.1-1.3B"}, "20.99712 0.79820 0.15114 0.6798 0.9458 32.01 144 1.88 -"),
        ({"method": "Ours Quant + Sparse","model": "Wan2.1-1.3B"}, "21.35417 0.80835 0.15398 0.7103 0.9338 32.01 110 2.45 -"),
        ({"method": "Baseline","model": "Wan2.1-14B"}, "- - - 0.6715 0.9528 637.52 1301 1.00 1.00"),
        ({"method": "SageAttention","model": "Wan2.1-14B"}, "24.33985 0.82283 0.15607 0.6724 0.9530 301.98 646 2.01 1.94"),
        ({"method": "SpargeAtten","model": "Wan2.1-14B"}, "21.38291 0.81452 0.21723 0.6350 0.9173 339.30 734 1.77 2.12"),
        ({"method": "SparseVideoGen","model": "Wan2.1-14B"}, "23.52881 0.80113 0.17032 0.6868 0.9489 259.79 613 2.12 3.13"),
        ({"method": "STA","model": "Wan2.1-14B"}, "22.65635 0.82024 0.19283 0.6577 0.9530 264.34 548 2.37 3.60"),
        ({"method": "Ours Quant + Sparse","model": "Wan2.1-14B"}, "25.74353 0.83171 0.07610 0.7103 0.9435 273.01 423 3.07 4.96"),
    ],
    benchmark="VBench",
)

coverage("Extracted Table 2 (p. 8). The second speedup is measured at 720p. Tile-size and sparsity-window ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
