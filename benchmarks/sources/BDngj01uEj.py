# BDngj01uEj  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"VBench","direction":"higher"},
], [
    ({"model":"MAGI-1","method":"BF16"}, "- - - 78.27"),
    ({"model":"SkyReels-V2","method":"BF16"}, "- - - 78.89"),
    ({"model":"MAGI-1","method":"QuaRot+RTN","format":"INT2","effective_bits":"2.75"}, "17.10 0.630 0.453 70.24"),
    ({"model":"MAGI-1","method":"QuaRot+RTN + correction","format":"INT2","effective_bits":"2.75"}, "22.97 0.801 0.165 78.02"),
    ({"model":"MAGI-1","method":"QVG","format":"INT2","effective_bits":"≈2.52"}, "23.01 0.826 0.132 77.81"),
    ({"model":"MAGI-1","method":"QVG + correction","format":"INT2","effective_bits":"≈2.52"}, "25.29 0.856 0.107 78.23"),
    ({"model":"SkyReels-V2","method":"RTN","format":"INT2","effective_bits":"2.75"}, "18.38 0.670 0.383 68.83"),
    ({"model":"SkyReels-V2","method":"RTN + correction","format":"INT2","effective_bits":"2.75"}, "18.39 0.743 0.269 80.04"),
    ({"model":"SkyReels-V2","method":"QuaRot+RTN","format":"INT2","effective_bits":"2.75"}, "19.20 0.708 0.319 71.44"),
    ({"model":"SkyReels-V2","method":"QuaRot+RTN + correction","format":"INT2","effective_bits":"2.75"}, "20.42 0.784 0.202 78.58"),
    ({"model":"HY-WorldPlay","method":"RTN","format":"INT2","effective_bits":"2.75"}, "16.96 0.573 0.390 –"),
    ({"model":"HY-WorldPlay","method":"RTN + correction","format":"INT2","effective_bits":"2.75"}, "17.15 0.577 0.311 –"),
    ({"model":"HY-WorldPlay","method":"QuaRot+RTN","format":"INT2","effective_bits":"2.75"}, "17.16 0.575 0.376 –"),
    ({"model":"HY-WorldPlay","method":"QuaRot+RTN + correction","format":"INT2","effective_bits":"2.75"}, "18.27 0.616 0.273 –"),
],
    benchmark="Video generation, prompt mean",
    notes="Fidelity metrics use the BF16 outputs as reference.")

coverage("Table 1 includes the complete SkyReels-V2 and HY-WorldPlay INT2 pairs and the two contiguous MAGI-1 pairs. MAGI-1 RTN is split across the page and omitted. Appendix standard errors and plots are not transcribed.")
