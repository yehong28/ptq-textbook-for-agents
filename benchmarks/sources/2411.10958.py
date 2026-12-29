# arXiv | 2411.10958

table(
    7, "Table 2",
    [
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower"},
        {"benchmark": "LAMBADA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MMLU","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Longbench","metric": "Score","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","model": "Llama3.1 (8B)"}, "6.013 0.815 0.635 49.40"),
        ({"method": "HadmdAttn","model": "Llama3.1 (8B)"}, "7.872 0.762 0.500 44.07"),
        ({"method": "SmoothAttn","model": "Llama3.1 (8B)"}, "7.180 0.783 0.541 44.69"),
        ({"method": "SageAttention","model": "Llama3.1 (8B)"}, "6.017 0.812 0.634 49.55"),
        ({"method": "SageAttn2-4b","model": "Llama3.1 (8B)"}, "6.256 0.798 0.607 48.79"),
        ({"method": "SageAttn2-8b","model": "Llama3.1 (8B)"}, "6.019 0.811 0.634 49.59"),
        ({"method": "Full-Precision","model": "GLM4 (9B)"}, "7.241 0.432 0.743 49.78"),
        ({"method": "HadmdAttn","model": "GLM4 (9B)"}, "7.989 0.435 0.669 45.97"),
        ({"method": "SmoothAttn","model": "GLM4 (9B)"}, "8.943 0.449 0.592 42.20"),
        ({"method": "SageAttention","model": "GLM4 (9B)"}, "7.243 0.433 0.744 49.79"),
        ({"method": "SageAttn2-4b","model": "GLM4 (9B)"}, "7.352 0.433 0.725 49.23"),
        ({"method": "SageAttn2-8b","model": "GLM4 (9B)"}, "7.242 0.432 0.745 49.60"),
    ],

)

table(
    7, "Table 2",
    [
        {"metric": "CLIPSIM","direction": "higher"},
        {"metric": "CLIP-T","direction": "higher"},
        {"metric": "VQA-a","direction": "higher"},
        {"metric": "VQA-t","direction": "higher"},
        {"metric": "FScore","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","model": "CogvideoX (1.5-5B)"}, "0.1778 0.9979 70.231 70.928 2.507"),
        ({"method": "HadmdAttn","model": "CogvideoX (1.5-5B)"}, "0.1576 0.9933 8.990 2.299 -"),
        ({"method": "SmoothAttn","model": "CogvideoX (1.5-5B)"}, "0.1559 0.9950 8.812 2.277 -"),
        ({"method": "FlashAttn3-fp8","model": "CogvideoX (1.5-5B)"}, "0.1562 0.9918 6.531 2.181 -"),
        ({"method": "SageAttn2-4b","model": "CogvideoX (1.5-5B)"}, "0.1721 0.9978 57.729 52.989 2.884"),
        ({"method": "SageAttn2-8b","model": "CogvideoX (1.5-5B)"}, "0.1775 0.9980 69.492 74.415 2.487"),
        ({"method": "Full-Precision","model": "HunyuanVideo"}, "0.1783 0.9995 82.516 75.934 0.604"),
        ({"method": "HadmdAttn","model": "HunyuanVideo"}, "0.1727 0.9989 7.514 0.762 0.175"),
        ({"method": "SmoothAttn","model": "HunyuanVideo"}, "0.1739 0.9988 6.987 0.609 0.148"),
        ({"method": "SageAttention","model": "HunyuanVideo"}, "0.1786 0.9995 82.496 79.843 0.597"),
        ({"method": "FlashAttn3-fp8","model": "HunyuanVideo"}, "0.1742 0.9941 4.433 1.460 -"),
        ({"method": "SageAttn2-4b","model": "HunyuanVideo"}, "0.1751 0.9995 81.478 65.371 0.610"),
        ({"method": "SageAttn2-8b","model": "HunyuanVideo"}, "0.1782 0.9996 81.786 75.354 0.586"),
        ({"method": "Full-Precision","model": "Mochi"}, "0.1798 0.9986 45.549 65.416 1.266"),
        ({"method": "HadmdAttn","model": "Mochi"}, "0.1733 0.9980 9.053 25.133 0.704"),
        ({"method": "SmoothAttn","model": "Mochi"}, "0.1687 0.9978 3.383 3.480 0.241"),
        ({"method": "SageAttention","model": "Mochi"}, "0.1800 0.9987 48.707 63.763 1.269"),
        ({"method": "FlashAttn3-fp8","model": "Mochi"}, "0.1762 0.9982 14.964 13.711 0.457"),
        ({"method": "SageAttn2-4b","model": "Mochi"}, "0.1783 0.9986 35.955 43.735 1.137"),
        ({"method": "SageAttn2-8b","model": "Mochi"}, "0.1797 0.9986 46.760 64.901 1.255"),
    ],
    benchmark="Open-Sora prompt sets",
)

table(
    7, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "CLIP","direction": "higher"},
        {"metric": "IR","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","model": "Flux (schnell)"}, "10.960 16.648 26.180 1.009"),
        ({"method": "HadmdAttn","model": "Flux (schnell)"}, "11.353 18.495 26.123 0.965"),
        ({"method": "SmoothAttn","model": "Flux (schnell)"}, "11.149 19.017 26.109 0.959"),
        ({"method": "SageAttention","model": "Flux (schnell)"}, "10.944 16.641 26.171 1.008"),
        ({"method": "SageAttn2-4b","model": "Flux (schnell)"}, "10.577 17.497 26.141 0.998"),
        ({"method": "SageAttn2-8b","model": "Flux (schnell)"}, "10.927 16.723 26.175 1.009"),
        ({"method": "Full-Precision","model": "Stable-Diffusion3.5 (turbo)"}, "14.105 15.646 25.505 0.902"),
        ({"method": "HadmdAttn","model": "Stable-Diffusion3.5 (turbo)"}, "14.259 15.909 25.513 0.886"),
        ({"method": "SmoothAttn","model": "Stable-Diffusion3.5 (turbo)"}, "14.161 15.649 25.510 0.887"),
        ({"method": "SageAttention","model": "Stable-Diffusion3.5 (turbo)"}, "14.140 15.678 25.503 0.902"),
        ({"method": "SageAttn2-4b","model": "Stable-Diffusion3.5 (turbo)"}, "14.097 15.397 25.487 0.895"),
        ({"method": "SageAttn2-8b","model": "Stable-Diffusion3.5 (turbo)"}, "14.106 15.647 25.499 0.901"),
    ],
    benchmark="MJHQ-30K",
)

table(
    9, "Table 5",
    [
        {"benchmark": "LAMBADA","metric": "Accuracy","direction": "higher","unit": "%"},
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "Full-Precision"}, "81.5% 6.013"),
        ({"method": "INT4 without smoothing"}, "72.6% 11.698"),
        ({"method": "INT4 with smoothing"}, "80.8% 6.219"),
    ],
    model="Llama3.1 (8B)",
    protocol="Q and K ablation with full-precision P and V",
)

coverage("Extracted Table 2 (p. 7), Table 5 (p. 9). Dataset names follow Appendix A.7. Values marked ✗ were unavailable. Table 5 includes the text model only, with a different accuracy scale from Table 2. Latency and kernel diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
