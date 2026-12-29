# Joint Branch-Space Transform Coding for Diffusion Activation Quantization with Classifier-Free Guidance
quality = [dict(metric=m, direction="lower" if m=="LPIPS" else "higher") for m in ("LPIPS","SSIM","PSNR")]
table(6, "Table 1", [dict(col, benchmark=b) for b in ("MJHQ","sDCI") for col in quality], [
    (dict(method="SVDQuant CFG-Cal."), "0.4775 0.5722 16.454 0.5310 0.4768 15.279"),
    (dict(method="SVDQuant CFG-Cal. + GCBT"), "0.4634 0.5829 16.547 0.5179 0.4872 15.352"),
], model="PixArt-Σ", weight_bits="4", activation_bits="4")
columns = [dict(col, benchmark=b) for b in ("MJHQ","sDCI") for col in quality]
table(7, "Table 2", columns, [
    (dict(method="SVDQuant", model="PixArt-Σ", activation_bits="4"), "0.327 0.651 17.472 0.355 0.574 16.450"),
    (dict(method="SVDQuant + GCBT", model="PixArt-Σ", activation_bits="4"), "0.296 0.695 17.917 0.319 0.625 17.017"),
    (dict(method="SVDQuant", model="SANA-1.6B", activation_bits="4"), "0.230 0.702 17.283 0.234 0.651 16.565"),
    (dict(method="SVDQuant + GCBT", model="SANA-1.6B", activation_bits="4"), "0.210 0.730 17.825 0.213 0.685 17.051"),
    (dict(method="Q-DiT", model="PixArt-Σ", activation_bits="8"), "0.269 0.711 17.939 0.281 0.648 17.135"),
    (dict(method="Q-DiT + GCBT", model="PixArt-Σ", activation_bits="8"), "0.266 0.715 18.009 0.278 0.654 17.192"),
    (dict(method="Q-DiT", model="SANA-1.6B", activation_bits="8"), "0.175 0.764 18.907 0.178 0.722 17.941"),
    (dict(method="Q-DiT + GCBT", model="SANA-1.6B", activation_bits="8"), "0.174 0.765 18.877 0.179 0.722 17.928"),
    (dict(method="SVDQuant", model="SD3.5-Large", activation_bits="4"), "0.394 0.674 16.242 0.386 0.653 15.898"),
    (dict(method="SVDQuant + GCBT", model="SD3.5-Large", activation_bits="4"), "0.378 0.690 16.385 0.371 0.667 16.018"),
], weight_bits="4", protocol="CFG 4.5, 256 paired prompts")
table(7, "Table 2", [dict(col, metric=col["metric"] + " gain, paired 95% CI", direction="higher") for col in columns], [
    (dict(method="SVDQuant + GCBT", model="PixArt-Σ", activation_bits="4"), ["[0.024, 0.038]","[0.039, 0.050]","[0.287, 0.607]","[0.029, 0.043]","[0.047, 0.057]","[0.418, 0.708]"]),
    (dict(method="SVDQuant + GCBT", model="SANA-1.6B", activation_bits="4"), ["[0.015, 0.026]","[0.023, 0.033]","[0.383, 0.703]","[0.016, 0.025]","[0.029, 0.038]","[0.364, 0.608]"]),
    (dict(method="Q-DiT + GCBT", model="PixArt-Σ", activation_bits="8"), ["[0.001, 0.005]","[0.003, 0.006]","[0.035, 0.106]","[0.001, 0.005]","[0.004, 0.007]","[0.019, 0.094]"]),
    (dict(method="SVDQuant + GCBT", model="SD3.5-Large", activation_bits="4"), ["[0.011, 0.021]","[0.013, 0.019]","[0.042, 0.243]","[0.010, 0.020]","[0.011, 0.018]","[0.031, 0.211]"]),
], weight_bits="4", protocol="CFG 4.5, 256 paired prompts", notes="Native minus GCBT for LPIPS, GCBT minus native for SSIM and PSNR.")
table(8, "Table 3", quality + [dict(metric=m, direction="higher") for m in ("subject consistency","aesthetic quality","imaging quality")], [
    (dict(method="OrbitQuant", model="Wan2.1-T2V-1.3B", protocol="CFG 5", activation_bits="4"), "0.545 0.497 12.871 0.957 0.527 0.672"),
    (dict(method="OrbitQuant + GCBT", model="Wan2.1-T2V-1.3B", protocol="CFG 5", activation_bits="4"), "0.504 0.518 12.965 0.975 0.584 0.675"),
    (dict(method="OrbitQuant", model="CogVideoX-2B", protocol="CFG 6", activation_bits="4"), "0.427 0.639 17.474 0.927 0.494 0.593"),
    (dict(method="OrbitQuant + GCBT", model="CogVideoX-2B", protocol="CFG 6", activation_bits="4"), "0.390 0.649 17.554 0.937 0.525 0.606"),
    (dict(method="ViDiT-Q", model="OpenSora v1.2", protocol="CFG 7", activation_bits="8", mixed_precision="W4A8-MP"), "0.544 0.540 13.871 0.935 0.455 0.490"),
    (dict(method="ViDiT-Q + GCBT", model="OpenSora v1.2", protocol="CFG 7", activation_bits="8", mixed_precision="W4A8-MP"), "0.541 0.542 13.891 0.938 0.459 0.493"),
    (dict(method="OrbitQuant port", model="Wan2.1-T2V-14B", protocol="CFG 5", activation_bits="4"), "0.431 0.590 15.021 0.971 0.588 0.704"),
    (dict(method="OrbitQuant port + GCBT", model="Wan2.1-T2V-14B", protocol="CFG 5", activation_bits="4"), "0.413 0.601 15.029 0.976 0.607 0.703"),
], weight_bits="4", benchmark="VBench", notes="256 paired prompts.")
table(8, "Table 4", quality, [
    (dict(method="Native"), "0.327 0.651 17.472"),
    (dict(method="Guidance"), "0.315 0.678 17.707"),
    (dict(method="GCBT"), "0.296 0.695 17.917"),
], benchmark="MJHQ", model="PixArt-Σ", protocol="SVDQuant, CFG 4.5, 256 prompts", weight_bits="4", activation_bits="4")
coverage("Main Tables 1–4. Table 2 intervals are paired improvements, separate from observed scores. The SANA Q-DiT interval ordering is ambiguous. Those intervals, later system results, figures and appendix are omitted.")
