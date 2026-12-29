# GpBZtJO3oD  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"VBench","direction":"higher"},
    {"metric":"Total KV","direction":"lower","unit":"GiB"},
], [
    ({"method":"Original","notes":"E2E time 437.63 s"}, "– – – 0.8129 20.96"),
    ({"method":"Quant VideoGen","notes":"KV compression 6.69×, speedup 0.86×"}, "17.58 0.5379 0.3887 0.7744 3.14"),
    ({"method":"TurboQuant","notes":"KV compression 5.01×, speedup 0.90×"}, "17.95 0.5459 0.3523 0.7918 4.18"),
    ({"method":"KVTC (32×)","notes":"KV compression 13.50×, speedup 0.92×"}, "18.56 0.5796 0.2900 0.7936 1.55"),
    ({"method":"NanoKV (32×)","notes":"KV compression 26.09×, speedup 0.96×"}, "19.56 0.6152 0.2399 0.8057 0.80"),
    ({"method":"NanoKV-Fast (32×)","notes":"KV compression 20.53×, speedup 1.06×"}, "19.04 0.5931 0.2787 0.7981 1.02"),
],
    model="HY-WorldPlay",
    benchmark="Video generation rollout comparison",
    protocol="Fidelity relative to uncompressed rollout")

table(7, "Table 1", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"VBench","direction":"higher"},
    {"metric":"Total KV","direction":"lower","unit":"GiB"},
], [
    ({"method":"Original","notes":"E2E time 306.70 s"}, "– – – 0.8293 11.48"),
    ({"method":"Quant VideoGen","notes":"KV compression 3.97×, speedup 0.91×"}, "16.52 0.5150 0.4115 0.7782 2.89"),
    ({"method":"TurboQuant","notes":"KV compression 5.01×, speedup 0.91×"}, "16.73 0.5314 0.3867 0.7951 2.29"),
    ({"method":"KVTC (32×)","notes":"KV compression 9.28×, speedup 0.57×"}, "18.83 0.6347 0.2380 0.8302 1.24"),
    ({"method":"NanoKV (32×)","notes":"KV compression 14.26×, speedup 0.92×"}, "19.08 0.6377 0.2425 0.8273 0.80"),
    ({"method":"NanoKV-Fast (32×)","notes":"KV compression 11.94×, speedup 1.04×"}, "18.79 0.6280 0.2498 0.8280 0.96"),
],
    model="Matrix-Game 3.5",
    benchmark="Video generation rollout comparison",
    protocol="Fidelity relative to uncompressed rollout")

table(7, "Table 1", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"VBench","direction":"higher"},
    {"metric":"Total KV","direction":"lower","unit":"GiB"},
], [
    ({"method":"Original","notes":"E2E time 132.40 s"}, "– – – 0.8254 20.71"),
    ({"method":"Quant VideoGen","notes":"KV compression 4.81×, speedup 0.87×"}, "20.46 0.6193 0.2310 0.8256 4.30"),
    ({"method":"TurboQuant","notes":"KV compression 4.51×, speedup 0.87×"}, "19.06 0.5650 0.2890 0.8235 4.59"),
    ({"method":"KVTC (32×)","notes":"KV compression 4.38×, speedup 0.79×"}, "20.10 0.6150 0.2431 0.8228 4.73"),
    ({"method":"NanoKV (32×)","notes":"KV compression 14.18×, speedup 0.93×"}, "20.81 0.6352 0.2156 0.8252 1.46"),
    ({"method":"NanoKV-Fast (32×)","notes":"KV compression 11.62×, speedup 0.98×"}, "20.68 0.6314 0.2183 0.8249 1.78"),
],
    model="LingBot-World",
    benchmark="Video generation rollout comparison",
    protocol="Fidelity relative to uncompressed rollout")

coverage("Table 1 includes quality, memory and the actual compression and speedup factors. Nominal ratios remain in method labels. The component ablation, plots and supplementary tables are excluded.")
