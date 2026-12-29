# FrameQuant: Flexible Low-Bit Quantization for Transformers
def models(labels):
    return [dict(model=m) for m in labels]
def bits(name,b):
    if b=="2.2":
        return dict(method=name, effective_bits=b, weight_bits="2", notes="Redundancy 1.1")
    if "." in b:
        return dict(method=name, effective_bits=b)
    return dict(method=name, weight_bits=b)
image = dict(benchmark="ImageNet-1K", split="validation", metric="top-1 accuracy", direction="higher", unit="%")
table(7, "Table 1", models("ViT-T ViT-S ViT-S/32 ViT-B DeiT-T DeiT-S DeiT-B Swin-S Swin-B Swin-B/384".split()), [
    (bits("Full-Precision","32"), "75.46 81.39 75.99 85.10 72.16 79.85 81.98 82.88 84.67 86.02"),
    (bits("PTQ4ViT","2"), "0.33 0.55 0.71 0.41 1.51 4.47 25.54 12.54 0.15 0.15"),
    (bits("GPTQ","2"), "0.40 0.40 0.39 29.26 1.60 4.23 41.00 43.54 47.38 57.52"),
    (bits("QuIP","2"), "1.42 21.98 19.00 77.54 12.93 51.62 75.51 71.58 74.91 79.85"),
    (bits("QuIP (with our 2σ clip)","2"), "9.10 48.96 41.41 79.54 30.49 65.70 77.69 76.34 79.17 82.40"),
    (bits("FrameQuant (r = 1.0)","2"), "8.92 48.10 41.16 79.53 31.73 66.35 77.62 77.91 80.16 82.44"),
    (bits("FrameQuant (r = 1.1)","2.2"), "25.79 61.51 53.85 80.93 46.48 70.43 78.67 78.77 81.33 83.42"),
    (bits("PTQ4ViT","3"), "18.32 36.18 22.20 21.43 51.73 69.65 75.35 73.01 69.46 70.68"),
], **image)
table(7, "Table 2", models(["ViT-L","ViT-H","DeiT III-L","DeiT III-H","Swin-L"]), [
    (bits("Full-Precision","32"), "85.84 87.59 86.97 87.19 85.95"),
    (bits("PTQ4ViT","2"), "37.05 00.18 2.14 55.57 -"),
    (bits("GPTQ","2"), "63.08 42.63 68.43 28.20 71.69"),
    (bits("QuIP","2"), "82.22 84.58 84.76 86.27 83.61"),
    (bits("QuIP (our 2σ clip)","2"), "83.17 85.31 85.48 86.38 84.27"),
    (bits("FrameQuant (r = 1.0)","2"), "83.22 85.49 85.45 86.62 84.25"),
    (bits("FrameQuant (r = 1.1)","2.2"), "83.67 85.99 85.75 86.68 84.42"),
    (bits("PTQ4ViT","3"), "81.26 78.92 83.63 85.39 -"),
], **image)
table(8, "Table 3", models(["ViT-S","ViT-B","ViT-H","DeiT III-S","DeiT III-B","DeiT III-H","Swin-S","Swin-B","Swin-L"]), [
    (dict(method="GPTQ"), "0.4 29.26 42.63 0.45 8.5 28.2 43.54 47.38 71.69"),
    (dict(method="GPTQ + TFF"), "0.88 59.87 68.75 1.48 29.92 84.33 61.01 60.21 79.52"),
    (dict(method="GPTQ + TFF + 2σ clip"), "48.10 79.53 85.49 51.13 77.99 86.62 77.91 80.16 84.25"),
    (dict(method="GPTQ + TFF + 2σ clip + redundancy 1.1"), "61.51 80.93 85.99 65.33 80.91 86.68 78.77 81.33 84.42"),
    (dict(method="Full Precision"), "81.39 85.1 87.59 83.06 85.7 87.19 82.79 84.7 85.95"),
], **image)
table(8, "Table 4", [dict(split=s) for s in ["matched","mismatched"]], [
    (bits("Full-Precision","32"), "84.19 84.67"),
    (bits("ZeroQuant","4.33"), "78.69 78.07"),
    (bits("ZeroQuant","3.66"), "54.91 56.45"),
    (bits("ZeroQuant","2.66"), "38.00 38.30"),
    (bits("FrameQuant","2.2"), "80.02 79.37"),
], model="BERT", benchmark="MNLI", metric="accuracy", direction="higher")
table(8, "Table 5", models(["OPT-125M","OPT-1.3B","OPT-2.7B","OPT-6.7B","Llama2-7B","Llama2-70B"]), [
    (bits("Full-Precision","16"), "27.65 14.62 12.47 10.86 5.68 3.32"),
    (bits("GPTQ","2"), "5.7e3 8.9e3 9.1e3 3.1e3 6.4e3 140.5"),
    (bits("QuIP","2"), "913.0 37.59 22.86 15.67 26.02 6.21"),
    (bits("FrameQuant","2"), "345.7 30.54 20.67 15.72 14.85 5.50"),
    (bits("FrameQuant","2.2"), "131.2 22.68 15.86 13.53 8.48 4.67"),
], benchmark="WikiText2", metric="perplexity", direction="lower")
llama = models(["Llama2-7B","Llama2-13B"])
table(8, "Table 6", llama, [
    (dict(method="Original model"), "13 25"),
    (dict(method="FrameQuant"), "2.1 3.6"),
], benchmark="Llama2 storage", metric="model size", unit="G", direction="lower")
table(9, "Table 7", llama, [
    (dict(method="GPTQ"), "1425.07 844.03"),
    (dict(method="FrameQuant"), "974.20 607.01"),
], benchmark="Llama2 inference", metric="throughput", hardware="Nvidia A100 GPU", unit="tokens/s", direction="higher")
coverage("All main-body Tables 1–7. The 2.2-bit FrameQuant entries reflect a 2-bit representation with redundancy. Tables 6 and 7 do not directly label width. Printed values including 00.18 and scientific notation retained. Figures and appendices excluded.")
