# ICLR | Ozl2QtZgxL

table(
    8, "Table 1",
    [
        {"metric": "PSNR","direction": "higher"},
        {"metric": "SSIM","direction": "higher"},
        {"metric": "LPIPS","direction": "lower"},
        {"metric": "Total memory (1 video)","direction": "lower","unit": "GB"},
        {"metric": "Total memory (16 videos)","direction": "lower","unit": "GB"},
        {"metric": "Latency overhead","direction": "lower"},
    ],
    [
        ({"method": "BF16","model": "HY-WorldPlay (285 frames)"}, "- - - 46.71 747.42 0.0%"),
        ({"method": "QVG-1","model": "HY-WorldPlay (285 frames)"}, "15.70 0.496 0.513 7.99 127.91 +7.8%"),
        ({"method": "QVG-4","model": "HY-WorldPlay (285 frames)"}, "16.66 0.540 0.438 13.36 213.82 +15.3%"),
        ({"method": "QVG-Pro","model": "HY-WorldPlay (285 frames)"}, "17.16 0.559 0.408 14.46 231.34 +17.7%"),
        ({"method": "AQUA-KV","model": "HY-WorldPlay (285 frames)"}, "17.12 0.560 0.399 12.66 104.03 +71.7%"),
        ({"method": "CORAL-KV (reusable)","model": "HY-WorldPlay (285 frames)"}, "16.98 0.551 0.406 6.90 102.90 +8.7%"),
        ({"method": "CORAL-KV (video-adapted)","model": "HY-WorldPlay (285 frames)"}, "17.38 0.568 0.392 9.74 148.26 +29.1%"),
        ({"method": "BF16","model": "MAGI-1 (192 frames)"}, "- - - 6.77 108.29 0.0%"),
        ({"method": "QVG-1","model": "MAGI-1 (192 frames)"}, "24.13 0.785 0.250 1.07 17.09 +2.6%"),
        ({"method": "QVG-4","model": "MAGI-1 (192 frames)"}, "26.14 0.830 0.207 1.58 25.20 +10.3%"),
        ({"method": "QVG-Pro","model": "MAGI-1 (192 frames)"}, "28.70 0.872 0.162 1.73 27.74 +9.6%"),
        ({"method": "AQUA-KV","model": "MAGI-1 (192 frames)"}, "28.13 0.861 0.159 1.09 14.26 +6.3%"),
        ({"method": "CORAL-KV (reusable)","model": "MAGI-1 (192 frames)"}, "31.09 0.899 0.127 0.99 14.84 +6.8%"),
        ({"method": "CORAL-KV (video-adapted)","model": "MAGI-1 (192 frames)"}, "32.47 0.913 0.111 1.15 17.35 +10.0%"),
    ],
    benchmark="MovieGen Extended",
    protocol="355 held-out prompts, latency overhead relative to BF16",
)

coverage("Extracted Table 1 (p. 8). One- and 16-video memory columns keep the shared predictor accounting. Boundary stability is not transcribed. Other tables, figures and appendix results remain outside this extraction.")
