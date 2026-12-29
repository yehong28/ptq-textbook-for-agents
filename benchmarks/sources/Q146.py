# SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization
table(3, "Table 1", [dict(method="FP16 input / FP16 accumulator"), dict(method="FP8 input / FP32 accumulator")], [
    (dict(hardware="RTX4090"), "2 2"),
    (dict(hardware="L40, L20, H100"), "1 2"),
], model=None, benchmark="Matrix multiplication", metric="speedup", unit="×", direction="higher",
   notes="Model-independent comparison with FP16 inputs and FP32 accumulation.")
text = [dict(benchmark="WikiText", metric="perplexity", direction="lower"), dict(benchmark="LAMBADA", metric="accuracy"),
        dict(benchmark="MMLU", metric="accuracy"), dict(benchmark="Longbench", metric="score")]
table(7, "Table 2", text, [
    (dict(method="Full-Precision", model="Llama3.1 (8B)"), "6.013 0.815 0.635 49.40"),
    (dict(method="HadmdAttn", model="Llama3.1 (8B)"), "7.872 0.762 0.500 44.07"),
    (dict(method="SmoothAttn", model="Llama3.1 (8B)"), "7.180 0.783 0.541 44.69"),
    (dict(method="SageAttention", model="Llama3.1 (8B)"), "6.017 0.812 0.634 49.55"),
    (dict(method="SageAttn2-4b", model="Llama3.1 (8B)"), "6.256 0.798 0.607 48.79"),
    (dict(method="SageAttn2-8b", model="Llama3.1 (8B)"), "6.019 0.811 0.634 49.59"),
    (dict(method="Full-Precision", model="GLM4 (9B)"), "7.241 0.432 0.743 49.78"),
    (dict(method="HadmdAttn", model="GLM4 (9B)"), "7.989 0.435 0.669 45.97"),
    (dict(method="SmoothAttn", model="GLM4 (9B)"), "8.943 0.449 0.592 42.20"),
    (dict(method="SageAttention", model="GLM4 (9B)"), "7.243 0.433 0.744 49.79"),
    (dict(method="SageAttn2-4b", model="GLM4 (9B)"), "7.352 0.433 0.725 49.23"),
    (dict(method="SageAttn2-8b", model="GLM4 (9B)"), "7.242 0.432 0.745 49.60"),
], shots="0", direction="higher")
table(7, "Table 2", [dict(metric=m) for m in ["CLIPSIM", "CLIP-T", "VQA-a", "VQA-t", "FScore"]], [
    (dict(method="Full-Precision", model="CogvideoX (1.5-5B)"), "0.1778 0.9979 70.231 70.928 2.507"),
    (dict(method="HadmdAttn", model="CogvideoX (1.5-5B)"), "0.1576 0.9933 8.990 2.299 ✗"),
    (dict(method="SmoothAttn", model="CogvideoX (1.5-5B)"), "0.1559 0.9950 8.812 2.277 ✗"),
    (dict(method="SageAttention", model="CogvideoX (1.5-5B)"), "✗ ✗ ✗ ✗ ✗"),
    (dict(method="FlashAttn3-fp8", model="CogvideoX (1.5-5B)"), "0.1562 0.9918 6.531 2.181 ✗"),
    (dict(method="SageAttn2-4b", model="CogvideoX (1.5-5B)"), "0.1721 0.9978 57.729 52.989 2.884"),
    (dict(method="SageAttn2-8b", model="CogvideoX (1.5-5B)"), "0.1775 0.9980 69.492 74.415 2.487"),
    (dict(method="Full-Precision", model="Hunyuan Video"), "0.1783 0.9995 82.516 75.934 0.604"),
    (dict(method="HadmdAttn", model="Hunyuan Video"), "0.1727 0.9989 7.514 0.762 0.175"),
    (dict(method="SmoothAttn", model="Hunyuan Video"), "0.1739 0.9988 6.987 0.609 0.148"),
    (dict(method="SageAttention", model="Hunyuan Video"), "0.1786 0.9995 82.496 79.843 0.597"),
    (dict(method="FlashAttn3-fp8", model="Hunyuan Video"), "0.1742 0.9941 4.433 1.460 ✗"),
    (dict(method="SageAttn2-4b", model="Hunyuan Video"), "0.1751 0.9995 81.478 65.371 0.610"),
    (dict(method="SageAttn2-8b", model="Hunyuan Video"), "0.1782 0.9996 81.786 75.354 0.586"),
    (dict(method="Full-Precision", model="Mochi"), "0.1798 0.9986 45.549 65.416 1.266"),
    (dict(method="HadmdAttn", model="Mochi"), "0.1733 0.9980 9.053 25.133 0.704"),
    (dict(method="SmoothAttn", model="Mochi"), "0.1687 0.9978 3.383 3.480 0.241"),
    (dict(method="SageAttention", model="Mochi"), "0.1800 0.9987 48.707 63.763 1.269"),
    (dict(method="FlashAttn3-fp8", model="Mochi"), "0.1762 0.9982 14.964 13.711 0.457"),
    (dict(method="SageAttn2-4b", model="Mochi"), "0.1783 0.9986 35.955 43.735 1.137"),
    (dict(method="SageAttn2-8b", model="Mochi"), "0.1797 0.9986 46.760 64.901 1.255"),
], benchmark="open-sora prompt sets", direction="higher", notes="✗ indicates inability to generate results.")
image = [dict(metric=m, direction="lower" if m in ("FID", "sFID") else "higher") for m in ("FID", "sFID", "CLIP", "IR")]
table(7, "Table 2", image, [
    (dict(method="Full-Precision", model="Flux (schnell)"), "10.960 16.648 26.180 1.009"),
    (dict(method="HadmdAttn", model="Flux (schnell)"), "11.353 18.495 26.123 0.965"),
    (dict(method="SmoothAttn", model="Flux (schnell)"), "11.149 19.017 26.109 0.959"),
    (dict(method="SageAttention", model="Flux (schnell)"), "10.944 16.641 26.171 1.008"),
    (dict(method="SageAttn2-4b", model="Flux (schnell)"), "10.577 17.497 26.141 0.998"),
    (dict(method="SageAttn2-8b", model="Flux (schnell)"), "10.927 16.723 26.175 1.009"),
    (dict(method="Full-Precision", model="Stable-Diffusion3.5 (turbo)"), "14.105 15.646 25.505 0.902"),
    (dict(method="HadmdAttn", model="Stable-Diffusion3.5 (turbo)"), "14.259 15.909 25.513 0.886"),
    (dict(method="SmoothAttn", model="Stable-Diffusion3.5 (turbo)"), "14.161 15.649 25.510 0.887"),
    (dict(method="SageAttention", model="Stable-Diffusion3.5 (turbo)"), "14.140 15.678 25.503 0.902"),
    (dict(method="SageAttn2-4b", model="Stable-Diffusion3.5 (turbo)"), "14.097 15.397 25.487 0.895"),
    (dict(method="SageAttn2-8b", model="Stable-Diffusion3.5 (turbo)"), "14.106 15.647 25.499 0.901"),
], benchmark="MJHQ-30K")
similarity = [dict(metric="CosSim", unit="%", direction="higher"), dict(metric="Relative L1", direction="lower"), dict(metric="RMSE", direction="lower")]
layers = dict(model="CogvideoX", benchmark="Attention accuracy across all layers")
table(9, "Table 4", similarity, [
    (dict(method="None"), "80.04 0.3906 0.2223"),
    (dict(method="HadmdAttn"), "79.77 0.3782 0.2180"),
    (dict(method="SmoothAttn"), "90.21 0.3383 0.1952"),
    (dict(method="Smooth K"), "98.07 0.1493 0.0743"),
    (dict(method="Smooth Q"), "98.30 0.1250 0.0712"),
    (dict(method="Smooth Q+K"), "99.46 0.0648 0.0334"),
], protocol="Smoothing", format="INT4 Q,K and FP8 P,V", **layers)
table(9, "Table 5", [
    dict(model="Llama3.1 (8B)", benchmark="LAMBADA", metric="accuracy", unit="%", shots="0", direction="higher"),
    dict(model="Llama3.1 (8B)", benchmark="WikiText", metric="perplexity", shots="0", direction="lower"),
    dict(model="CogVideoX", benchmark="open-sora prompt sets", metric="VQA-t", direction="higher"),
], [
    (dict(method="Full-Precision"), "81.5 6.013 75.360"),
    (dict(method="INT4 Quantization without smoothing"), "72.6 11.698 24.670"),
    (dict(method="INT4 Quantization with Q+K smoothing"), "80.8 6.219 75.147"),
], notes="P and V stay in full precision.")
table(9, "Table 6", similarity, [
    (dict(method="Per-token"), "99.45 0.0649 0.0335"),
    (dict(method="Per-thread"), "99.45 0.0622 0.0313"),
    (dict(method="Per-block"), "98.03 0.1492 0.0744"),
    (dict(method="Per-tensor"), "97.15 0.1800 0.0865"),
], protocol="Granularity", **layers)
table(9, "Table 7", similarity, [
    (dict(method="P,V INT8"), "77.05 0.5618 0.5044"),
    (dict(method="P,V E5M2"), "99.20 0.0905 0.0903"),
    (dict(method="P,V E4M3"), "99.44 0.0683 0.0347"),
    (dict(method="P,V FP16"), "99.45 0.0649 0.0335"),
], protocol="Smoothed INT4 Q,K", **layers)
table(9, "Table 8", [dict(method=m) for m in ["Original", "SageAttn 2-8b", "SageAttn 2-4b"]], [
    (dict(model="CogvideoX (2B)", hardware="RTX4090"), "86 54 52"),
    (dict(model="CogvideoX (1.5-5B)", hardware="RTX4090"), "1040 577 555"),
    (dict(model="HunyuanVideo", hardware="L20"), "2221 1486 1435"),
    (dict(model="Mochi", hardware="L20"), "2336 1316 1190"),
    (dict(model="Llama3.1 (8B)", hardware="RTX4090", protocol="48K token", metric="time to first token"), "9.2 5.7 5.6"),
    (dict(model="Llama3.1 (8B)", hardware="L20", protocol="100K token", metric="time to first token"), "39.9 25.4 23.2"),
], benchmark="End-to-end generation", metric="latency", direction="lower", unit="s")
coverage("Main-body Tables 1–2 and 4–8. Table 3 defines kernel formats. Model sizes from §4.1 and benchmark names including LAMBADA from Appendix A.7. No appendix scores or figure data.")
