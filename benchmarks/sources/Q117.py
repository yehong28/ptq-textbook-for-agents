# Efficient Generative Modeling with Residual Vector Quantization-Based Tokens
table(8,"Table 2",[dict(metric="FID without CFG",direction="lower"),dict(metric="FID with CFG",direction="lower"),dict(metric="Maximum batch size",direction="higher")],[
    (dict(model="MaskGIT 277M",method="MaskGIT",protocol="Code length 256"), "6.18 - -"),
    (dict(model="DiT-XL/2 675M",method="DiT-XL/2",protocol="Code length 256"), "9.62 2.27 1159"),
    (dict(model="VAR-d16 310M",method="VAR-d16",protocol="Code length 256"), "12.18 3.30 247"),
    (dict(model="VAR-d20 600M",method="VAR-d20",protocol="Code length 256"), "8.60 2.57 148"),
    (dict(model="VAR-d24 1.0B",method="VAR-d24",protocol="Code length 256"), "6.43 2.09 102"),
    (dict(model="VAR-d30 2.0B",method="VAR-d30",protocol="Code length 256"), "5.31 1.92 60"),
    (dict(model="MAR-B 208M",method="MAR-B",protocol="Code length 256"), "3.48 2.31 1738"),
    (dict(model="MAR-L 479M",method="MAR-L",protocol="Code length 256"), "2.60 1.78 1167"),
    (dict(model="MAR-H 943M",method="MAR-H",protocol="Code length 256"), "2.35 1.55 812"),
    (dict(model="RQ-Transformer 1.4B",method="RQ-Transformer",protocol="Code length 64"), "8.71 3.89 1151"),
    (dict(model="RQ-Transformer 3.8B",method="RQ-Transformer",protocol="Code length 64"), "7.55 3.80 390"),
    (dict(model="ResGen-rvq8 576M",method="ResGen-rvq8",protocol="Code length 64"), "6.56 2.71 1995"),
    (dict(model="ResGen-rvq16 576M",method="ResGen-rvq16",protocol="Code length 64"), "6.04 1.93 1915"),
],benchmark="ImageNet 256×256",notes="Class-conditional generation. RQ-Transformer uses rejection sampling in the CFG column. Includes results cited by the authors.")
coverage("Table 2, image generation with residual vector quantization. Omits ablations and continuation tasks.")
