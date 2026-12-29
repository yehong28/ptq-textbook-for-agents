# Q415  Switchable Token-Specific Codebook Quantization For Face Image Compression

table(9, "Table 1", [
    {"metric":"MeanAcc","direction":"higher","unit":"%"},
    {"metric":"IDS","direction":"higher"},
    {"metric":"Rate","direction":"lower","unit":"bpp"},
], [
    ({"method":"JPEG 2000","model":"JPEG 2000","format":"0.0100 bpp"}, "56.98 0.0312 0.0100"),
    ({"method":"JPEG 2000","model":"JPEG 2000","format":"0.0500 bpp"}, "85.64 0.3551 0.0500"),
    ({"method":"CodeFormer","model":"CodeFormer","format":"2D, 256 tokens"}, "89.99 0.6210 0.0390"),
    ({"method":"MaskGit-VQGAN","model":"MaskGit-VQGAN","format":"2D, 256 tokens"}, "90.70 0.6314 0.0469"),
    ({"method":"TiTok-S","model":"TiTok-S","format":"1D, 128 tokens"}, "87.56 0.5764 0.0234"),
    ({"method":"TiTok-L","model":"TiTok-L","format":"1D, 32 tokens"}, "65.07 0.1812 0.0059"),
    ({"method":"Ours(MaskGit-VQGAN)","model":"MaskGit-VQGAN","format":"2D, 256 tokens"}, "93.51(+2.81↑) 0.6659 0.0469"),
    ({"method":"Ours(TiTok-S)","model":"TiTok-S","format":"1D, 128 tokens"}, "91.66(+4.10↑) 0.6120 0.0234"),
    ({"method":"Ours(TiTok-L)","model":"TiTok-L","format":"1D, 32 tokens"}, "73.13(+8.06↑) 0.2583 0.0059"),
],
    benchmark="LFW, CFP-FP, AgeDB, CPLFW, CALFW",
    protocol="Face compression and reconstruction at 256 × 256",
    notes="MeanAcc includes any parenthesized gain over the corresponding baseline. IDS is the cosine similarity of features.")

table(10, "Table 2", [
    {"metric":"MeanAcc","direction":"higher","unit":"%"},
    {"metric":"IDS","direction":"higher"},
    {"metric":"Inference time per image","direction":"lower","unit":"s"},
    {"metric":"Storage","direction":"lower","unit":"MB"},
], [
    ({"model":"MaskGit-VQGAN","method":"Switchable token-specific codebook, NN","format":"256 tokens, 1 codebooks, size 4096, 0.0469 bpp"}, "93.51 0.6659 0.1554 1122.70"),
    ({"model":"MaskGit-VQGAN","method":"Switchable token-specific codebook, NN","format":"256 tokens, 16 codebooks, size 1024, 0.0391 bpp"}, "92.23 0.6264 0.1771 4194.70"),
    ({"model":"MaskGit-VQGAN","method":"Switchable token-specific codebook, CR","format":"256 tokens, 16 codebooks, size 1024, 0.0391 bpp"}, "92.22 0.6253 0.1544 354.70"),
    ({"model":"TiTok-S","method":"Switchable token-specific codebook, NN","format":"128 tokens, 1 codebooks, size 4096, 0.0234 bpp"}, "91.66 0.6120 0.1437 122.68"),
    ({"model":"TiTok-S","method":"Switchable token-specific codebook, NN","format":"128 tokens, 256 codebooks, size 256, 0.0157 bpp"}, "87.60 0.5180 0.1496 482.71"),
    ({"model":"TiTok-S","method":"Switchable token-specific codebook, CR","format":"128 tokens, 256 codebooks, size 256, 0.0157 bpp"}, "87.54 0.5125 0.1450 100.21"),
    ({"model":"TiTok-L","method":"Switchable token-specific codebook, NN","format":"32 tokens, 1 codebooks, size 4096, 0.0059 bpp"}, "73.13 0.2583 0.1744 1163.47"),
    ({"model":"TiTok-L","method":"Switchable token-specific codebook, NN","format":"32 tokens, 256 codebooks, size 256, 0.0040 bpp"}, "66.02 0.1885 0.1750 1253.50"),
    ({"model":"TiTok-L","method":"Switchable token-specific codebook, CR","format":"32 tokens, 256 codebooks, size 256, 0.0040 bpp"}, "65.65 0.1864 0.1741 1157.87"),
],
    benchmark="LFW, CFP-FP, AgeDB, CPLFW, CALFW",
    protocol="Face compression and reconstruction at 256 × 256",
    hardware="V100 for inference time",
    notes="NN is nearest-neighbor search and CR is codebook routing.")

coverage("Tables 1 and 2 include image quality, rates, routing variants, storage and inference latency. The codebook sharing ablation and utilization breakdown remain outstanding.")
