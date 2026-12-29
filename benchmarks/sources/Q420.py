# Q420  EditInfinity: Image Editing with Binary-Quantized Generative Models

table(7, "Table 1", [
    {"metric":"PSNR","direction":"higher"},
    {"metric":"LPIPS × 10³","direction":"lower"},
    {"metric":"MSE × 10⁴","direction":"lower"},
    {"metric":"SSIM × 10²","direction":"higher"},
    {"metric":"Whole","direction":"higher"},
    {"metric":"Edited","direction":"higher"},
    {"metric":"IR × 10","direction":"higher"},
], [
    ({"method":"P2P","model":"Stable Diffusion v1.4"}, "17.87 208.80 219.88 71.14 25.01 22.44 0.017"),
    ({"method":"MasaCtrl","model":"Stable Diffusion v1.4"}, "22.17 106.62 86.97 79.67 23.96 21.16 -1.66"),
    ({"method":"P2P-Zero","model":"Stable Diffusion v1.4"}, "20.44 172.22 144.12 74.67 22.80 20.54 -6.59"),
    ({"method":"NTI","model":"Stable Diffusion v1.4"}, "27.03 60.67 35.86 84.11 24.75 21.86 2.77"),
    ({"method":"PnP-Inv","model":"Stable Diffusion v1.5"}, "22.46 106.06 80.45 79.68 25.41 22.62 4.17"),
    ({"method":"NP","model":"Stable Diffusion v1.4"}, "26.21 69.01 39.73 83.40 24.61 21.87 2.42"),
    ({"method":"StableFlow","model":"FLUX.1-dev"}, "21.64 92.28 115.21 84.94 24.65 21.70 1.88"),
    ({"method":"RF-Edit","model":"FLUX.1-dev"}, "23.22 131.18 75.00 81.44 25.22 22.40 5.18"),
    ({"method":"Gemini","model":"Gemini"}, "23.22 105.17 188.63 81.10 25.28 22.28 5.30"),
    ({"method":"EditInfinity","model":"Infinity"}, "27.95 33.08 24.27 92.12 26.41 23.47 5.88"),
],
    benchmark="PIE-Bench",
    notes="PSNR, LPIPS, MSE and SSIM measure background preservation. Whole, Edited and IR are the alignment columns. Gemini has no base model specified.")

table(7, "Table 2", [
    {"split":"Overall"},
    {"split":"Single Object"},
    {"split":"Two Object"},
    {"split":"Counting"},
    {"split":"Colors"},
    {"split":"Position"},
    {"split":"Attribute Binding"},
], [
    ({"model":"Stable Diffusion v1.4"}, "0.42 0.97 0.39 0.33 0.73 0.03 0.05"),
    ({"model":"Stable Diffusion v1.5"}, "0.43 0.97 0.38 0.35 0.76 0.04 0.06"),
    ({"model":"FLUX.1-dev"}, "0.66 0.98 0.81 0.74 0.79 0.22 0.45"),
    ({"model":"Infinity-2B"}, "0.66 0.98 0.78 0.63 0.83 0.25 0.53"),
],
    method="Base model",
    benchmark="GenEval",
    prompt="No prompt rewriting",
    metric="GenEval score",
    direction="higher")

coverage("Tables 1–2 cover editing and the separate base-model generation comparison. The runtime and component ablations remain outstanding.")
