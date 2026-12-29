# Q172  Q-Sched: Pushing the Boundaries of Few-Step Diffusion Models with Quantization-Aware Scheduling

table(6, "Table 1", [
    {"model":"PCM (SD v1.5)","metric":"FID","direction":"lower"},
    {"model":"PCM (SD v1.5)","metric":"CLIPScore","direction":"higher"},
    {"model":"LCM (SD v1.5)","metric":"FID","direction":"lower"},
    {"model":"LCM (SD v1.5)","metric":"CLIPScore","direction":"higher"},
], [
    ({"method":"Original","format":"FP16","protocol":"2 NFEs","notes":"Latency 148 ms on RTX A6000"}, "24.17 25.489 38.74 25.155"),
    ({"method":"Original","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"2 NFEs","notes":"Latency 136 ms on RTX A6000"}, "28.70 25.343 40.93 24.886"),
    ({"method":"PTQD","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"2 NFEs","notes":"Latency 137 ms on RTX A6000"}, "23.33 25.265 37.59 24.919"),
    ({"method":"Q-Sched","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"2 NFEs","notes":"Latency 136 ms on RTX A6000"}, "22.24 25.543 32.50 25.152"),
    ({"method":"Original","format":"FP16","protocol":"4 NFEs","notes":"Latency 193 ms on RTX A6000"}, "23.29 25.482 31.94 25.969"),
    ({"method":"Original","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"4 NFEs","notes":"Latency 172 ms on RTX A6000"}, "23.08 25.557 38.41 25.456"),
    ({"method":"PTQD","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"4 NFEs","notes":"Latency 172 ms on RTX A6000"}, "19.42 25.639 39.72 24.678"),
    ({"method":"Q-Sched","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"4 NFEs","notes":"Latency 172 ms on RTX A6000"}, "17.39 25.715 26.98 25.336"),
    ({"method":"Original","format":"FP16","protocol":"8 NFEs","notes":"Latency 286 ms on RTX A6000"}, "20.15 25.714 27.34 26.052"),
    ({"method":"Original","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"8 NFEs","notes":"Latency 245 ms on RTX A6000"}, "18.48 25.664 27.55 25.397"),
    ({"method":"PTQD","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"8 NFEs","notes":"Latency 246 ms on RTX A6000"}, "15.85 25.770 28.06 25.241"),
    ({"method":"Q-Sched","format":"W4A8","weight_bits":"4","activation_bits":"8","protocol":"8 NFEs","notes":"Latency 245 ms on RTX A6000"}, "16.83 25.698 25.82 25.214"),
],
    benchmark="COCO 30k")

table(6, "Table 2", [
    {"metric":"FID","direction":"lower"},
    {"metric":"FID-SD","direction":"lower"},
    {"metric":"CLIPScore","direction":"higher"},
], [
    ({"method":"TCD","format":"FP16"}, "18.65 10.45 26.531"),
    ({"method":"TCD","format":"W4A8","weight_bits":"4","activation_bits":"8"}, "22.70 12.51 26.241"),
    ({"method":"PTQD","format":"W4A8","weight_bits":"4","activation_bits":"8"}, "161.96 176.29 25.910"),
    ({"method":"Q-Sched","format":"W4A8","weight_bits":"4","activation_bits":"8"}, "18.89 12.17 26.513"),
],
    benchmark="COCO-30k",
    model="PCM (Stable Diffusion XL)",
    protocol="2-step")

coverage("Tables 1 and 2 include both consistency model families, all schedules and full precision. Human preference proxies and optimization ablations in Tables 3–5 remain outside this extraction.")
