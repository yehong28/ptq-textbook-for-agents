# SVDQuant: Absorbing Outliers by Low-Rank Component for 4-Bit Diffusion Models
cols = [dict(benchmark=b, metric=m, direction=d) for b in ["MJHQ", "sDCI"] for m,d in
        [("FID","lower"), ("ImageReward","higher"), ("LPIPS","lower"), ("PSNR","higher")]]
table(8, "Table 1", cols, [
    (dict(method="BF16", format="BF16"), "20.3 0.953 – – 24.8 1.02 – –"),
    (dict(method="SVDQuant", format="INT", weight_bits="8", activation_bits="8"), "20.4 0.948 0.089 27.0 24.7 1.02 0.106 24.9"),
    (dict(method="NF4", format="NF4", weight_bits="4", activation_bits="16"), "20.6 0.910 0.272 19.5 24.9 0.986 0.292 18.2"),
    (dict(method="SVDQuant", format="INT", weight_bits="4", activation_bits="4"), "19.9 0.935 0.223 21.0 24.2 1.01 0.240 19.7"),
    (dict(method="SVDQuant", format="NVFP", weight_bits="4", activation_bits="4"), "20.4 0.937 0.208 21.4 24.7 1.01 0.218 20.2"),
], model="FLUX.1-dev", protocol="50 steps")
table(8, "Table 1", cols, [
    (dict(method="BF16", format="BF16"), "19.2 0.938 – – 20.8 0.932 – –"),
    (dict(method="SVDQuant", format="INT", weight_bits="8", activation_bits="8"), "19.2 0.966 0.120 22.9 20.7 0.975 0.133 21.3"),
    (dict(method="NF4", format="NF4", weight_bits="4", activation_bits="16"), "18.9 0.943 0.257 18.2 20.7 0.953 0.263 17.1"),
    (dict(method="SVDQuant", format="INT", weight_bits="4", activation_bits="4"), "18.3 0.951 0.258 18.3 20.1 0.979 0.260 17.2"),
    (dict(method="SVDQuant", format="NVFP", weight_bits="4", activation_bits="4"), "19.0 0.968 0.227 19.0 20.5 0.979 0.226 18.1"),
], model="FLUX.1-schnell", protocol="4 steps")
table(8, "Table 1", cols, [
    (dict(method="FP16", format="FP16"), "16.6 0.944 – – 24.8 0.966 - -"),
    (dict(method="ViDiT-Q", format="INT", weight_bits="8", activation_bits="8"), "15.7 0.944 0.137 22.5 23.5 0.974 0.163 20.4"),
    (dict(method="SVDQuant", format="INT", weight_bits="8", activation_bits="8"), "16.3 0.955 0.109 23.7 24.2 0.969 0.129 21.8"),
    (dict(method="ViDiT-Q", format="INT", weight_bits="4", activation_bits="8"), "37.3 0.573 0.611 12.0 40.6 0.600 0.629 11.2"),
    (dict(method="ViDiT-Q", format="INT", weight_bits="4", activation_bits="4"), "412 -2.27 0.854 6.44 425 -2.28 0.838 6.70"),
    (dict(method="SVDQuant", format="INT", weight_bits="4", activation_bits="4"), "19.2 0.878 0.323 17.6 25.9 0.918 0.352 16.5"),
    (dict(method="SVDQuant", format="NVFP", weight_bits="4", activation_bits="4"), "16.6 0.940 0.271 18.5 22.9 0.971 0.298 17.2"),
], model="PixArt-Σ", protocol="20 steps")
table(8, "Table 1", cols, [
    (dict(method="BF16", format="BF16"), "20.6 0.952 – – 29.9 0.847 – –"),
    (dict(method="RTN", format="INT", weight_bits="4", activation_bits="4"), "20.5 0.894 0.339 15.3 28.6 0.807 0.371 13.8"),
    (dict(method="SVDQuant", format="INT", weight_bits="4", activation_bits="4"), "19.3 0.935 0.220 17.8 28.1 0.846 0.242 16.2"),
    (dict(method="RTN", format="NVFP", weight_bits="4", activation_bits="4"), "19.7 0.932 0.237 17.3 29.0 0.829 0.265 15.6"),
    (dict(method="SVDQuant", format="NVFP", weight_bits="4", activation_bits="4"), "20.0 0.955 0.177 19.0 29.3 0.846 0.196 17.3"),
], model="SANA-1.6B", protocol="20 steps")
table(8, "Table 1", cols, [
    (dict(method="FP16", format="FP16"), "24.3 0.845 – – 24.7 0.705 – –"),
    (dict(method="MixDQ", format="INT", weight_bits="8", activation_bits="8"), "24.1 0.834 0.147 21.7 25.0 0.690 0.157 21.6"),
    (dict(method="SVDQuant", format="INT", weight_bits="8", activation_bits="8"), "24.3 0.845 0.100 24.0 24.8 0.701 0.110 23.7"),
    (dict(method="MixDQ", format="INT", weight_bits="4", activation_bits="8"), "27.7 0.708 0.402 15.7 25.9 0.610 0.415 15.7"),
    (dict(method="MixDQ", format="INT", weight_bits="4", activation_bits="4"), "353 -2.26 0.685 11.0 373 -2.28 0.686 11.3"),
    (dict(method="SVDQuant", format="INT", weight_bits="4", activation_bits="4"), "24.6 0.816 0.262 18.1 26.0 0.671 0.272 18.0"),
    (dict(method="SVDQuant", format="NVFP", weight_bits="4", activation_bits="4"), "24.4 0.832 0.231 18.9 25.2 0.688 0.238 18.9"),
], model="SDXL-Turbo", protocol="4 steps")
table(8, "Table 1", cols, [
    (dict(method="FP16", format="FP16"), "16.6 0.729 – – 22.5 0.573 – –"),
    (dict(method="TensorRT", format="INT", weight_bits="8", activation_bits="8"), "20.2 0.591 0.247 22.0 25.4 0.453 0.265 21.7"),
    (dict(method="SVDQuant", format="INT", weight_bits="8", activation_bits="8"), "16.6 0.718 0.119 26.4 22.4 0.574 0.129 25.9"),
    (dict(method="SVDQuant", format="INT", weight_bits="4", activation_bits="4"), "20.6 0.601 0.288 21.0 26.2 0.477 0.307 20.7"),
    (dict(method="SVDQuant", format="NVFP", weight_bits="4", activation_bits="4"), "18.3 0.640 0.250 21.8 23.9 0.502 0.261 21.7"),
], model="SDXL", protocol="30 steps")
coverage("Table 1 quality and similarity for all six models. PixArt-Σ FP16 has no reference similarity scores. Figures excluded.")
