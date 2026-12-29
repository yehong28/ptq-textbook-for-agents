# Q442 | Luminance-Aware Statistical Quantization: Unsupervised Hierarchical Learning for Illumination Enhancement

table(
    9, "Table 1",
    [
        {"metric": "PSNR","direction": "higher","benchmark": "LOLv1"},
        {"metric": "SSIM","direction": "higher","benchmark": "LOLv1"},
        {"metric": "LPIPS","direction": "lower","benchmark": "LOLv1"},
        {"metric": "PSNR","direction": "higher","benchmark": "LSRW"},
        {"metric": "SSIM","direction": "higher","benchmark": "LSRW"},
        {"metric": "LPIPS","direction": "lower","benchmark": "LSRW"},
        {"metric": "NIQE","direction": "lower","benchmark": "DICM"},
        {"metric": "PI","direction": "lower","benchmark": "DICM"},
        {"metric": "NIQE","direction": "lower","benchmark": "NPE"},
        {"metric": "PI","direction": "lower","benchmark": "NPE"},
        {"metric": "NIQE","direction": "lower","benchmark": "VV"},
        {"metric": "PI","direction": "lower","benchmark": "VV"},
    ],
    [
        ({"model": "RetinexNet","method": "RetinexNet"}, "16.774 0.462 0.390 15.609 0.414 0.393 4.487 3.242 4.732 3.219 5.881 3.727"),
        ({"model": "KinD++","method": "KinD++"}, "17.752 0.758 0.198 16.085 0.394 0.366 4.027 3.999 4.005 3.144 3.586 2.773"),
        ({"model": "LCDPNet","method": "LCDPNet"}, "14.506 0.575 0.312 15.689 0.474 0.344 4.110 3.250 4.126 3.127 5.039 3.347"),
        ({"model": "URetinexNet","method": "URetinexNet"}, "19.842 0.824 0.128 18.271 0.518 0.295 4.774 3.565 4.028 3.153 3.851 2.891"),
        ({"model": "SMG","method": "SMG"}, "23.814 0.809 0.144 17.579 0.538 0.456 6.224 4.228 5.300 3.627 5.752 3.757"),
        ({"model": "PyDiff","method": "PyDiff"}, "23.275 0.859 0.108 17.264 0.510 0.335 4.499 3.792 4.082 3.268 4.360 3.678"),
        ({"model": "Zero-DCE","method": "Zero-DCE"}, "14.861 0.562 0.330 15.867 0.443 0.315 3.951 3.149 3.826 2.918 5.080 3.307"),
        ({"model": "EnGAN","method": "EnGAN"}, "17.606 0.653 0.319 17.106 0.463 0.322 3.832 3.256 3.775 2.953 3.689 2.749"),
        ({"model": "SCI","method": "SCI"}, "14.784 0.525 0.333 15.242 0.419 0.321 4.519 3.700 4.124 3.534 5.312 3.648"),
        ({"model": "PairLIE","method": "PairLIE"}, "19.514 0.731 0.254 17.602 0.501 0.323 4.282 3.469 4.661 3.543 3.373 2.734"),
        ({"model": "SCL-LLE","method": "SCL-LLE"}, "10.754 0.506 0.382 13.110 0.310 0.396 5.129 3.809 4.873 3.692 5.513 4.316"),
        ({"model": "NeRCo","method": "NeRCo"}, "19.738 0.740 0.239 17.844 0.535 0.371 4.107 3.345 3.902 3.037 3.765 3.094"),
        ({"model": "LigDiff","method": "LigDiff"}, "20.453 0.803 0.192 18.555 0.539 0.311 3.724 3.144 3.618 2.879 2.941 2.558"),
        ({"model": "LASQ","method": "LASQ"}, "20.375 0.814 0.191 18.137 0.547 0.308 3.715 3.128 3.571 2.764 2.777 2.623"),
        ({"model": "LASQ++","method": "LASQ++"}, "20.481 0.807 0.205 18.584 0.540 0.316 3.723 3.137 3.601 2.789 2.850 2.691"),
    ],
    notes="LASQ uses luminance statistics for image enhancement. LASQ++ includes unpaired normal-light references.",
)

coverage("Extracted Table 1 (p. 9). Vision results for statistical luminance quantization. Efficiency and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
