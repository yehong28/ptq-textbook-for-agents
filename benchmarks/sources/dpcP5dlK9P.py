# ICLR | dpcP5dlK9P

table(
    7, "Table 1",
    [
        {"metric": "BOPs (%)","direction": "lower"},
        {"metric": "FID r","direction": "lower"},
        {"metric": "FID b","direction": "lower"},
        {"metric": "KID r (×10³)","direction": "lower"},
        {"metric": "KID b (×10³)","direction": "lower"},
        {"metric": "IS","direction": "higher"},
        {"metric": "CLIP","direction": "higher"},
        {"metric": "HPSv2","direction": "higher"},
        {"metric": "ImageReward","direction": "higher"},
    ],
    [
        ({"method": "bf16","model": "ScaleDiff-FLUX.1-schnell","effective_bits": "16.00"}, "100.0 45.6 - 12.2 - 12.15 27.04 0.2800 0.648"),
        ({"method": "SVDQuant (Li et al., 2025)","model": "ScaleDiff-FLUX.1-schnell","effective_bits": "4.48"}, "25.3 44.0 15.6 10.7 −0.1 12.46 27.10 0.2806 0.648"),
        ({"method": "ViDiT-Q-style (Zhao et al., 2025b)","model": "ScaleDiff-FLUX.1-schnell","effective_bits": "6.08"}, "33.9 45.7 19.2 12.2 0.3 12.00 27.01 0.2809 0.635"),
        ({"method": "SegQuant-G (Zhang et al., 2026)","model": "ScaleDiff-FLUX.1-schnell","effective_bits": "4.55"}, "31.7 44.0 16.6 11.1 −0.2 12.39 27.09 0.2812 0.670"),
        ({"method": "PyraQuant on SVDQuant","model": "ScaleDiff-FLUX.1-schnell","effective_bits": "2.00"}, "13.6 39.7 17.5 7.0 1.0 12.52 27.11 0.2833 0.658"),
        ({"method": "fp16","model": "ScaleDiff-SDXL","effective_bits": "16.00"}, "100.0 37.3 - 3.8 - 12.40 28.20 0.2929 0.749"),
        ({"method": "SmoothQuant (Xiao et al., 2023)","model": "ScaleDiff-SDXL","effective_bits": "8.01"}, "34.9 36.1 18.5 3.7 1.8 11.99 28.51 0.2860 0.697"),
        ({"method": "SegQuant-G (Zhang et al., 2026)","model": "ScaleDiff-SDXL","effective_bits": "9.05"}, "51.9 37.1 13.1 3.7 −0.3 12.21 28.22 0.2928 0.742"),
        ({"method": "CacheQuant-style (Liu et al., 2025)","model": "ScaleDiff-SDXL","effective_bits": "1.60"}, "7.0 112.1 110.5 65.3 64.6 7.08 19.00 0.2205 −1.886"),
        ({"method": "RTN-W8","model": "ScaleDiff-SDXL","effective_bits": "8.45"}, "33.8 37.1 10.5 3.6 −0.2 12.65 28.22 0.2925 0.739"),
        ({"method": "PyraQuant on RTN-W8","model": "ScaleDiff-SDXL","effective_bits": "5.33"}, "24.3 37.3 11.9 3.8 0.0 12.40 28.06 0.2904 0.768"),
        ({"method": "PyraQuant on RTN-W4","model": "ScaleDiff-SDXL","effective_bits": "3.88"}, "20.0 36.8 18.7 4.0 0.6 12.30 28.02 0.2865 0.731"),
    ],
    benchmark="UltraHR-eval4K",
    protocol="2,000 prompts at 4096²",
)

coverage("Extracted Table 1 (p. 7). Effective bits are computation weighted. Reference r uses UltraHR images and b uses matched 16-bit outputs. Weight storage, deployment and ablation panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
