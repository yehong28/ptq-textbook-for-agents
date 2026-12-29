# Q240  Training-Free Vector Quantization via Gaussian VAEs

table(6, "Table 2", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"rFID","direction":"lower"},
], [
    ({"method":"TokenBridge∗","model":"TokenBridge∗","format":"0.375 bpp"}, "- - - 1.11"),
    ({"method":"OpenMagViT-V2∗","model":"OpenMagViT-V2∗","format":"0.07 bpp"}, "21.63 0.111 0.640 1.17"),
    ({"method":"ReVQ-256T∗","model":"ReVQ-256T∗","format":"0.07 bpp"}, "21.96 0.121 0.640 2.05"),
    ({"method":"GQ (Ours)","model":"GQ (Ours)","format":"0.07 bpp"}, "22.30 0.116 0.642 1.04"),
    ({"method":"VQGAN-Taming∗","model":"VQGAN-Taming∗","format":"0.22 bpp"}, "23.38 - - 1.190"),
    ({"method":"VQGAN-SD∗","model":"VQGAN-SD∗","format":"0.22 bpp"}, "- - - 1.140"),
    ({"method":"Llama-Gen-32∗","model":"Llama-Gen-32∗","format":"0.22 bpp"}, "24.44 0.064 0.768 0.590"),
    ({"method":"FlowMo-Hi∗","model":"FlowMo-Hi∗","format":"0.22 bpp"}, "24.93 0.073 0.785 0.560"),
    ({"method":"GQ (Ours)","model":"GQ (Ours)","format":"0.22 bpp"}, "25.31 0.064 0.762 0.491"),
    ({"method":"BSQ∗","model":"BSQ∗","format":"0.28 bpp"}, "27.78 0.063 0.817 0.990"),
    ({"method":"GQ (Ours)","model":"GQ (Ours)","format":"0.28 bpp"}, "27.86 0.054 0.804 0.424"),
],
    benchmark="ImageNet",
    protocol="Reconstruction",
    notes="∗ entries come from prior publications.")

coverage("Table 2 records the four quality metrics at the reported rates. Training cost, parameters, other reconstruction settings, generation and ablations remain untranscribed.")
