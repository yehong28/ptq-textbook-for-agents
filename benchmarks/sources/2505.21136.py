# arXiv | 2505.21136

table(
    4, "Table 3",
    [
        {"benchmark": "WikiText","metric": "Perplexity","direction": "lower"},
        {"benchmark": "LAMBADA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "NIAH","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","model": "Llama3.1"}, "6.013 0.815 0.906"),
        ({"method": "SageAttn2(8+8)","model": "Llama3.1"}, "6.019 0.811 0.903"),
        ({"method": "SageAttn2++(8+8)","model": "Llama3.1"}, "6.020 0.813 0.901"),
    ],

)

table(
    4, "Table 3",
    [
        {"metric": "CLIPSIM","direction": "higher"},
        {"metric": "CLIP-T","direction": "higher"},
        {"metric": "VQA-a","direction": "higher"},
        {"metric": "VQA-t","direction": "higher"},
        {"metric": "FScore","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","model": "CogvideoX (2B)"}, "0.179 0.997 74.499 74.642 4.974"),
        ({"method": "SageAttn2(4+8)","model": "CogvideoX (2B)"}, "0.179 0.997 76.309 66.396 4.386"),
        ({"method": "SageAttn2(8+8)","model": "CogvideoX (2B)"}, "0.178 0.997 74.322 74.447 4.899"),
        ({"method": "SageAttn2++(4+8)","model": "CogvideoX (2B)"}, "0.179 0.997 74.387 66.568 4.333"),
        ({"method": "SageAttn2++(8+8)","model": "CogvideoX (2B)"}, "0.179 0.997 76.309 73.165 4.386"),
        ({"method": "Full-Precision","model": "HunyuanVideo"}, "0.175 0.999 77.437 52.731 1.169"),
        ({"method": "SageAttn2(4+8)","model": "HunyuanVideo"}, "0.176 0.999 73.282 55.141 0.968"),
        ({"method": "SageAttn2(8+8)","model": "HunyuanVideo"}, "0.175 0.999 78.145 54.878 1.176"),
        ({"method": "SageAttn2++(4+8)","model": "HunyuanVideo"}, "0.176 0.999 73.282 52.258 0.968"),
        ({"method": "SageAttn2++(8+8)","model": "HunyuanVideo"}, "0.175 0.999 78.569 51.080 1.192"),
        ({"method": "Full-Precision","model": "Wan"}, "0.172 0.999 53.255 59.989 1.843"),
        ({"method": "SageAttn2(4+8)","model": "Wan"}, "0.176 0.998 29.728 38.533 0.994"),
        ({"method": "SageAttn2(8+8)","model": "Wan"}, "0.172 0.999 49.794 55.712 1.870"),
        ({"method": "SageAttn2++(4+8)","model": "Wan"}, "0.176 0.998 29.728 38.023 0.994"),
        ({"method": "SageAttn2++(8+8)","model": "Wan"}, "0.172 0.999 50.876 57.140 1.902"),
    ],
    benchmark="Open-Sora prompt sets",
)

table(
    4, "Table 3",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "sFID","direction": "lower"},
        {"metric": "CLIP","direction": "higher"},
        {"metric": "IR","direction": "higher"},
    ],
    [
        ({"method": "Full-Precision","model": "Flux"}, "165.117 147.831 31.401 0.912"),
        ({"method": "SageAttn2(4+8)","model": "Flux"}, "164.170 147.185 31.358 0.910"),
        ({"method": "SageAttn2(8+8)","model": "Flux"}, "163.185 146.101 31.453 0.905"),
        ({"method": "SageAttn2++(4+8)","model": "Flux"}, "164.170 147.185 31.358 0.910"),
        ({"method": "SageAttn2++(8+8)","model": "Flux"}, "163.555 146.036 31.445 0.902"),
        ({"method": "Full-Precision","model": "Stable-Diffusion3.5"}, "166.369 146.514 31.876 0.929"),
        ({"method": "SageAttn2(4+8)","model": "Stable-Diffusion3.5"}, "164.610 147.350 31.912 0.914"),
        ({"method": "SageAttn2(8+8)","model": "Stable-Diffusion3.5"}, "164.971 148.498 31.964 0.931"),
        ({"method": "SageAttn2++(4+8)","model": "Stable-Diffusion3.5"}, "164.610 147.350 31.912 0.914"),
        ({"method": "SageAttn2++(8+8)","model": "Stable-Diffusion3.5"}, "165.842 146.465 31.968 0.929"),
    ],
    benchmark="COCO annotations",
)

coverage("Extracted Table 3 (p. 4). Appendix A.2 specifies LAMBADA, Open-Sora prompts and COCO annotations. Precision pairs retain the authors’ notation. Kernel speedups and layerwise errors are omitted. Other tables, figures and appendix results remain outside this extraction.")
