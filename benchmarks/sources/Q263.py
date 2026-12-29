# Q263  IVQ: Structured and Lightweight Vector Quantization via Binary Hierarchical Composition Inspired by $\textitIChing$

table(9, "Table 4", [
    {"metric":"CU","direction":"higher"},
    {"metric":"FID","direction":"lower"},
    {"metric":"IS","direction":"higher"},
    {"metric":"PSNR","direction":"higher"},
], [
    ({"model":"ViT-VQGAN","method":"ViT-VQGAN","format":"Codebook size 8192"}, "4.6% 23.15 87.30 21.79"),
    ({"model":"RQ-VAE","method":"RQ-VAE","format":"Codebook size 8192"}, "100% 5.36 107.85 20.23"),
    ({"model":"VQVAE","method":"VQVAE","format":"Codebook size 4096"}, "100% 12.26 81.53 16.39"),
    ({"model":"ViT-VQVAE","method":"ViT-VQVAE","format":"Codebook size 4096"}, "76% 2.95 151.33 16.87"),
    ({"model":"IVQVAE","method":"IVQVAE","format":"Codebook size 78"}, "100% 8.84 98.66 17.15"),
    ({"model":"ViT-IVQVAE","method":"ViT-IVQVAE","format":"Codebook size 78"}, "100% 2.77 159.23 17.85"),
],
    benchmark="ImageNet-1k",
    split="Test",
    protocol="Visual reconstruction, 30k images per Section 4.4")

coverage("Table 4 captures the image reconstruction comparison with actual codebook sizes. Quantization diagnostics, audio, video-to-music and ablation tables remain outstanding.")
