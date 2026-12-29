# On the Cross-Branch Correlation of Quantization Error in Classifier-Free Guidance
dist = [dict(model=x,metric="trajectory distance",benchmark="BF16 sampler") for x in
        "SD1.5 SDXL DiT SD3.5 PixArt SANA Hunyuan Wan2.x Qwen3 Llama Qwen2.5".split()]
summary = [dict(metric=m,model="Covered backbones",benchmark="Summary",direction="higher" if m=="Pref." else "lower")
           for m in ["Normalized aggregate distance","Mean FID","Pref.","p99"]]
table(6, "Table 1", dist + summary, [
    (dict(method="BF16 (reference)"), "0 0 0 0 0 0 0 0 0 0 0 0 12.60 0.728 0"),
    (dict(method="Det., shared per-tensor",weight_bits="4",activation_bits="8"), "0.090 0.187 0.113 0.080 0.113 0.085 0.164 0.096 0.123 0.122 0.117 0.483 17.02 0.627 0.123"),
    (dict(method="Default (per-branch)",weight_bits="4",activation_bits="8"), "0.202 0.361 0.271 0.193 0.229 0.196 0.313 0.214 0.246 0.258 0.267 0.973 19.16 0.500 0.180"),
    (dict(method="Stoch., independent",weight_bits="4",activation_bits="8"), "0.258 0.516 0.328 0.235 0.338 0.239 0.460 0.278 0.348 0.337 0.332 1.330 20.39 0.410 0.212"),
    (dict(method="Stoch., shared rand.",weight_bits="4",activation_bits="8"), "0.008 0.020 0.012 0.008 0.013 0.008 0.019 0.009 0.012 0.014 0.013 0.046 13.92 0.721 0.018"),
    (dict(method="Stoch., antithetic",weight_bits="4",activation_bits="8"), "0.483 1.011 0.645 0.457 0.657 0.464 0.904 0.566 0.681 0.691 0.684 2.545 24.23 0.171 0.304"),
    (dict(method="Oracle, one grid",weight_bits="4",activation_bits="8"), "0.008 0.019 0.013 0.009 0.011 0.006 0.019 0.008 0.012 0.014 0.013 0.044 14.01 0.722 0.020"),
    (dict(method="Shared scale, per coord.",weight_bits="4",activation_bits="8"), "0.067 0.140 0.089 0.064 0.087 0.063 0.126 0.075 0.094 0.091 0.088 0.359 16.46 0.653 0.109"),
    (dict(method="Shared scale, per channel",weight_bits="4",activation_bits="8"), "0.082 0.159 0.100 0.072 0.099 0.072 0.141 0.085 0.111 0.106 0.101 0.410 16.79 0.640 0.114"),
    (dict(method="Shared scale, per tensor",weight_bits="4",activation_bits="8"), "0.092 0.180 0.116 0.081 0.114 0.083 0.164 0.096 0.117 0.118 0.113 0.459 17.00 0.629 0.129"),
    (dict(method="Shared scale, output layer",weight_bits="4",activation_bits="8"), "0.178 0.310 0.233 0.168 0.187 0.161 0.271 0.191 0.207 0.223 0.236 0.851 18.72 0.535 0.165"),
    (dict(method="Shared scale + rand.",weight_bits="4",activation_bits="8"), "0.064 0.137 0.086 0.061 0.089 0.063 0.122 0.071 0.091 0.088 0.087 0.343 16.43 0.659 0.105"),
], protocol="w=7.5, image and video at 28 steps",direction="lower")
table(6, "Table 1", summary, [
    (dict(method="Q-Diffusion",weight_bits="4",activation_bits="8"), "0.881 18.22 0.540 0.177"),
    (dict(method="PTQD",weight_bits="4",activation_bits="8"), "0.824 18.21 0.551 0.169"),
    (dict(method="TFMQ-DM",weight_bits="4",activation_bits="8"), "0.784 18.02 0.561 0.162"),
    (dict(method="MixDQ",weight_bits="4",activation_bits="8"), "0.739 17.75 0.571 0.162"),
    (dict(method="Q-DiT",weight_bits="4",activation_bits="8"), "0.746 18.46 0.559 0.151"),
    (dict(method="PTQ4DiT",weight_bits="4",activation_bits="8"), "0.699 18.33 0.564 0.151"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="8"), "0.770 – – 0.173"),
    (dict(method="SVDQuant",weight_bits="4",activation_bits="4"), "1.680 21.64 0.331 0.225"),
], protocol="w=7.5, image and video at 28 steps",notes="Each published method covers a different subset of models.")
table(7, "Table 2", [dict(metric="trajectory distance"),dict(benchmark="COCO 2014 validation",metric="FID"),
    dict(metric="distance gain vs default",direction="higher")], [
    (dict(protocol="Schedule constant"), "0.140 18.80 0.221"),
    (dict(protocol="Schedule linear"), "0.066 17.05 0.103"),
    (dict(protocol="Schedule interval"), "0.052 16.55 0.079"),
    (dict(protocol="Schedule dynamic"), "0.089 17.53 0.144"),
    (dict(protocol="Recipe W8A8"), "0.026 15.90 0.041"),
    (dict(protocol="Recipe W4A8"), "0.140 18.80 0.221"),
    (dict(protocol="Recipe FP8"), "0.037 16.23 0.058"),
    (dict(protocol="Recipe per-channel W4"), "0.120 18.24 0.188"),
    (dict(protocol="Recipe SmoothQuant+W8A8"), "0.024 15.57 0.034"),
    (dict(protocol="Steps 4"), "0.066 17.38 0.103"),
    (dict(protocol="Steps 12"), "0.106 18.27 0.158"),
    (dict(protocol="Steps 28"), "0.140 18.80 0.221"),
    (dict(protocol="Steps 50"), "0.177 19.53 0.237"),
    (dict(protocol="Steps 100"), "0.233 20.32 0.356"),
], model="SDXL", method="PairRound",benchmark="BF16 sampler",direction="lower")
table(7, "Table 2", [dict(metric="Aggregate trajectory distance", protocol=p) for p in ["Alone","+PairRound"]] +
      [dict(metric="Reduction",unit="%",direction="higher")] + [dict(metric="FID",protocol=p) for p in ["Alone","+PairRound"]], [
    (dict(method="Q-Diffusion",weight_bits="4",activation_bits="8"), "0.881 0.335 62.0 18.22 15.59"),
    (dict(method="PTQD",weight_bits="4",activation_bits="8"), "0.824 0.317 61.5 18.21 15.69"),
    (dict(method="TFMQ-DM",weight_bits="4",activation_bits="8"), "0.784 0.300 61.7 18.02 15.49"),
    (dict(method="MixDQ",weight_bits="4",activation_bits="8"), "0.739 0.291 60.6 17.75 15.40"),
    (dict(method="Q-DiT",weight_bits="4",activation_bits="8"), "0.746 0.281 62.3 18.46 16.15"),
    (dict(method="PTQ4DiT",weight_bits="4",activation_bits="8"), "0.699 0.276 60.5 18.33 16.31"),
    (dict(method="ViDiT-Q",weight_bits="4",activation_bits="8"), "0.770 0.289 62.5 – –"),
    (dict(method="SVDQuant",weight_bits="4",activation_bits="4"), "1.680 0.252 85.0 21.64 17.86"),
], model="Covered backbones",benchmark="Composability",direction="lower")
coverage("Table 1 coupling and shared-scale results plus published method summaries. Table 2 SDXL and published methods. Stack ablations, remaining per-backbone breakdowns and later tables excluded.")
