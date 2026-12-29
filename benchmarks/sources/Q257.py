# Q257  Unveiling And Addressing Dimensional Collapse In Vector Quantization Models Via Codebook Regularization

table(6, "Table 2", [
    {"metric":"Util","direction":"higher"},
    {"metric":"rFID","direction":"lower"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"ER","direction":"higher"},
], [
    ({"method":"VQGAN (Esser et al., 2021)","model":"VQGAN","format":"Latent dim 128, CB size 16384","protocol":"128 × 128, ratio 8"}, "4.5% 5.12 0.20 21.32 68.3 7.1"),
    ({"method":"VQGAN+Lcr","model":"VQGAN","format":"Latent dim 128, CB size 16384","protocol":"128 × 128, ratio 8"}, "5.7% 3.98 0.17 22.16 70.4 16.3"),
    ({"method":"VQGAN (Esser et al., 2021)","model":"VQGAN","format":"Latent dim 128, CB size 65536","protocol":"128 × 128, ratio 8"}, "1.4% 3.74 0.17 22.20 70.6 8.2"),
    ({"method":"VQGAN+Lcr","model":"VQGAN","format":"Latent dim 128, CB size 65536","protocol":"128 × 128, ratio 8"}, "1.4% 3.06 0.14 22.65 72.65 14.3"),
    ({"method":"SimVQ (Zhu et al., 2025)","model":"SimVQ","format":"Latent dim 128, CB size 65,536","protocol":"128 × 128, ratio 8"}, "100.0% 2.24 0.12 24.15 78.40 9.7"),
    ({"method":"SimVQ + Lcr","model":"SimVQ","format":"Latent dim 128, CB size 65536","protocol":"128 × 128, ratio 8"}, "100.0% 1.99 0.11 24.33 79.5 14.7"),
    ({"method":"SimVQ (Zhu et al., 2025)","model":"SimVQ","format":"Latent dim 128, CB size 262,144","protocol":"128 × 128, ratio 8"}, "100.0% 1.99 0.11 24.68 80.30 9.3"),
    ({"method":"SimVQ + Lcr","model":"SimVQ","format":"Latent dim 128, CB size 262,144","protocol":"128 × 128, ratio 8"}, "100.0% 1.55 0.10 24.99 81.2 16.4"),
    ({"method":"LlamaGen (Sun et al., 2024)","model":"LlamaGen","format":"Latent dim 8, CB size 16384","protocol":"256 × 256, ratio 16"}, "96.8% 2.13 0.21 20.79 67.52 6.8"),
    ({"method":"VQGAN-LC† (Zhu et al., 2024)","model":"VQGAN-LC","format":"Latent dim 8, CB size 16384","protocol":"256 × 256, ratio 16"}, "99.9% 3.01 0.22 - 56.4 -"),
    ({"method":"Open-MAGVIT2† (Luo et al., 2024)","model":"Open-MAGVIT2","format":"Latent dim 0, CB size 16384","protocol":"256 × 256, ratio 16"}, "100% 1.58 0.22 - - -"),
    ({"method":"Open-MAGVIT2† (Luo et al., 2024)","model":"Open-MAGVIT2","format":"Latent dim 0, CB size 262144","protocol":"256 × 256, ratio 16"}, "100% 1.17 0.20 - - -"),
    ({"method":"IBQ (Shi et al., 2025)†","model":"IBQ","format":"Latent dim 256, CB size 16384","protocol":"256 × 256, ratio 16"}, "95.5% 1.53 0.22 21.10 57.02 12.4"),
    ({"method":"IBQ + Lcr","model":"IBQ","format":"Latent dim 256, CB size 16384","protocol":"256 × 256, ratio 16"}, "100% 1.32 0.20 22.53 59.36 20.3"),
    ({"method":"IBQ (Shi et al., 2025)†","model":"IBQ","format":"Latent dim 256, CB size 262,144","protocol":"256 × 256, ratio 16"}, "84.3% 1.00 0.20 21.86 59.77 13.8"),
    ({"method":"IBQ + Lcr","model":"IBQ","format":"Latent dim 256, CB size 262,144","protocol":"256 × 256, ratio 16"}, "100% 0.91 0.19 22.83 62.13 21.8"),
],
    benchmark="ImageNet",
    notes="† denotes numbers from the IBQ paper. The 128 × 128 SimVQ + Lcr row with 262,144 entries gives 1.55 rFID in the table and 1.50 in the prose.")

coverage("Table 2 covers both reconstruction resolutions and includes codebook utilization and effective rank. Generation, spectral analysis and sensitivity tables are outstanding.")
