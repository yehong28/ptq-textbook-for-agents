# Q426 | Advanced Sign Language Video Generation with Compressed and Quantized Multi-Condition Tokenization

table(
    9, "Table 3",
    [
        {"metric": "FID","direction": "lower","benchmark": "RWTH-2014T"},
        {"metric": "CLIP-FID","direction": "lower","benchmark": "RWTH-2014T"},
        {"metric": "FVD","direction": "lower","benchmark": "RWTH-2014T"},
        {"metric": "IDS","direction": "higher","benchmark": "RWTH-2014T"},
        {"metric": "FID","direction": "lower","benchmark": "How2Sign"},
        {"metric": "CLIP-FID","direction": "lower","benchmark": "How2Sign"},
        {"metric": "FVD","direction": "lower","benchmark": "How2Sign"},
        {"metric": "IDS","direction": "higher","benchmark": "How2Sign"},
    ],
    [
        ({"method": "SignGAN [61]","model": "SignGAN [61]"}, "547.90 167.70 1431.38 0.463 667.44 210.11 2766.97 0.538"),
        ({"method": "SignGAN w/ AnimateAnyone [29]","model": "SignGAN"}, "595.99 161.97 1330.54 0.462 679.41 215.05 2484.39 0.533"),
        ({"method": "SignGen [47]","model": "SignGen [47]"}, "644.06 184.66 1715.32 0.515 815.69 186.32 3538.49 0.539"),
        ({"method": "SignViP (Ours)","model": "SignViP (Ours)"}, "508.91 154.10 1025.45 0.571 575.67 109.61 2207.67 0.624"),
    ],

)

table(
    9, "Table 4",
    [
        {"metric": "FVD","direction": "lower","benchmark": "RWTH-2014T"},
        {"metric": "SSIM","direction": "higher","benchmark": "RWTH-2014T"},
        {"metric": "PSNR","direction": "higher","benchmark": "RWTH-2014T"},
        {"metric": "LPIPS","direction": "lower","benchmark": "RWTH-2014T"},
        {"metric": "Hand SSIM","direction": "higher","benchmark": "RWTH-2014T"},
        {"metric": "FVD","direction": "lower","benchmark": "How2Sign"},
        {"metric": "SSIM","direction": "higher","benchmark": "How2Sign"},
        {"metric": "PSNR","direction": "higher","benchmark": "How2Sign"},
        {"metric": "LPIPS","direction": "lower","benchmark": "How2Sign"},
        {"metric": "Hand SSIM","direction": "higher","benchmark": "How2Sign"},
    ],
    [
        ({"model": "ControlNet [88]","method": "ControlNet [88]"}, "556.63 0.784 19.50 0.137 0.483 427.22 0.826 21.32 0.116 0.657"),
        ({"model": "AnimateAnyone [29]","method": "AnimateAnyone [29]"}, "365.42 0.794 20.06 0.121 0.505 293.18 0.821 21.54 0.103 0.663"),
        ({"model": "Sign Video Diffusion Model (Ours)","method": "Sign Video Diffusion Model (Ours)"}, "275.22 0.829 22.91 0.089 0.614 210.63 0.855 23.11 0.074 0.752"),
    ],

)

coverage("Extracted Table 3 (p. 9), Table 4 (p. 9). Video quality and generative comparisons for the sign-video pipeline. The FSQ versus VQ control appears as curves in Figure 4. Back-translation and condition ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
