# GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration
def cfg(method,w,a,ft="-"):
    row = dict(method=method,weight_bits=w,activation_bits=a)
    if ft!="-":
        row["training"]="FT-Free "+ft
    if "*" in method:
        row["notes"]="Authors' implementation"
    return row
wiki = dict(benchmark="WikiText2",metric="perplexity",direction="lower")
image = dict(benchmark="ImageNet",metric="accuracy",direction="higher")
models = ["LLaMA3-8B","LLaMA3-70B","LLaMA2-7B","LLaMA2-13B","LLaMA2-70B"]
table(6, "Table 1", [dict(model=m) for m in ["DeiT-S","DeiT-B"]], [
    (cfg("Pretrained","16","16","-"), "79.8 81.3"),
    (cfg("PTQ4ViT","4","4","✓"), "34.1 64.4"),
    (cfg("APQ-ViT","4","4","✓"), "43.6 67.5"),
    (cfg("PD-Quant","4","4","✗"), "64.9 60.1"),
    (cfg("RepQ-ViT","4","4","✓"), "69.0 75.6"),
    (cfg("GPTQ","4","4","✓"), "71.9 77.7"),
    (cfg("GPTAQ","4","4","✓"), "72.8 78.4"),
    (cfg("RepQ-ViT*","2","4","✓"), "0.23 0.30"),
    (cfg("GPTQ","2","4","✓"), "38.4 61.0"),
    (cfg("GPTAQ","2","4","✓"), "46.8 62.2"),
], **image)
table(6, "Table 1", [dict(model=m) for m in models], [
    (cfg("Pretrained","16","16","-"), "6.14 2.85 5.47 4.88 3.32"),
    (cfg("OmniQuant","4","4","✗"), "- - 14.3 12.3 41.1"),
    (cfg("QLLM","4","4","✗"), "- - 11.8 9.09 7.00"),
    (cfg("DuQuant","4","4","✗"), "8.06 - 6.08 5.33 3.76"),
    (cfg("QuaRot","4","4","✓"), "9.91 46.6 7.98 5.93 4.03"),
    (cfg("QuaRot+GPTQ","4","4","✓"), "7.80 9.44 6.00 5.30 3.71"),
    (cfg("QuaRot+ GPTAQ","4","4","✓"), "7.37 6.93 5.86 5.17 3.69"),
    (cfg("QuaRot","2","4","✓"), "6.0e5 3.9e4 7.7e3 5.6e3 1.5e3"),
    (cfg("QuaRot+GPTQ","2","4","✓"), "102 444 32.6 15.5 6.68"),
    (cfg("QuaRot+GPTAQ","2","4","✓"), "17.9 39.1 11.2 8.57 5.64"),
], **wiki)
names = ["PiQA","ARC easy","ARC challenge","HellaSwag","Winogrande","BoolQ"]
def accuracy(tasks,shots=None):
    return [dict(benchmark=b,metric="accuracy",direction="higher",shots=shots) for b in tasks] + [
        dict(benchmark=", ".join(tasks),metric="average accuracy",direction="higher",shots=shots)]
quality = [wiki]+accuracy(names,"0")
cost = dict(benchmark="Quantization",metric="GPU hours including rotation",direction="lower",unit="GPU hours",hardware="A100")
table(7, "Table 2", [cost]+quality, [
    (dict(model="LLaMA3-8B", **cfg("FP16","16","16","✓")), "- 6.44 80.7 77.7 53.7 79.1 73.2 81.1 74.3"),
    (dict(model="LLaMA3-8B", **cfg("QuaRot+GPTQ","4","4","✓")), "0+0.2 7.80 75.0 70.5 43.5 73.9 66.3 73.2 67.1"),
    (dict(model="LLaMA3-8B", **cfg("QuaRot+GPTAQ","4","4","✓")), "0+0.3 7.36 78.2 72.7 44.8 75.4 69.1 77.5 69.6"),
    (dict(model="LLaMA3-8B", **cfg("SpinQuant+GPTQ","4","4","✗")), "4.0+0.2 7.26 78.4 74.6 46.8 76.0 69.7 73.4 69.8"),
    (dict(model="LLaMA3-8B", **cfg("SpinQuant+GPTAQ","4","4","✗")), "4.0+0.3 7.19 78.7 75.9 48.4 76.1 70.6 78.2 71.3"),
    (dict(model="LLaMA3-70B", **cfg("FP16","16","16","✓")), "- 3.32 84.4 85.9 64.3 84.9 80.7 85.1 80.4"),
    (dict(model="LLaMA3-70B", **cfg("QuaRot+GPTQ","4","4","✓")), "0.1+1.8 9.44 74.6 65.0 38.7 64.2 62.7 69.3 62.4"),
    (dict(model="LLaMA3-70B", **cfg("QuaRot+GPTAQ","4","4","✓")), "0.1+2.7 6.94 78.2 73.2 49.0 72.6 68.3 73.3 69.1"),
    (dict(model="LLaMA3-70B", **cfg("SpinQuant+GPTQ","4","4","✗")), "28+1.8 6.14 79.8 76.6 54.3 78.8 73.5 80.7 73.9"),
    (dict(model="LLaMA3-70B", **cfg("SpinQuant+GPTAQ","4","4","✗")), "28+2.7 5.00 82.1 81.4 58.2 82.5 76.8 85.1 77.7"),
    (dict(model="LLaMA2-7B", **cfg("FP16","16","16","✓")), "- 5.47 79.0 74.6 46.5 76.0 68.9 77.7 70.5"),
    (dict(model="LLaMA2-7B", **cfg("OmniQuant","4","4","✗")), "2.1 14.6 65.9 43.9 30.8 53.5 55.1 - 49.9"),
    (dict(model="LLaMA2-7B", **cfg("QLLM","4","4","✗")), "1.1 11.8 67.7 44.4 30.9 58.5 56.6 - 51.6"),
    (dict(model="LLaMA2-7B", **cfg("DuQuant","4","4","✗")), "2.1 6.08 75.7 50.0 37.5 69.7 63.9 69.2 61.0"),
    (dict(model="LLaMA2-7B", **cfg("QuaRot+GPTQ","4","4","✓")), "0+0.2 6.00 77.2 70.4 42.6 73.0 65.7 74.5 67.2"),
    (dict(model="LLaMA2-7B", **cfg("QuaRot+GPTAQ","4","4","✓")), "0+0.3 5.85 77.3 70.6 43.7 73.6 67.6 75.8 68.1"),
    (dict(model="LLaMA2-7B", **cfg("SpinQuant+GPTQ","4","4","✗")), "3.3+0.2 5.90 76.7 70.2 43.3 73.1 65.2 73.7 67.1"),
    (dict(model="LLaMA2-7B", **cfg("SpinQuant+GPTAQ","4","4","✗")), "3.3+0.3 5.85 77.3 71.9 43.8 72.9 68.0 74.3 68.0"),
    (dict(model="LLaMA2-13B", **cfg("FP16","16","16","✓")), "- 4.88 80.5 77.5 49.2 79.4 72.4 80.6 73.3"),
    (dict(model="LLaMA2-13B", **cfg("OmniQuant","4","4","✗")), "3.2 12.3 69.8 47.2 33.8 59.3 55.5 - 53.1"),
    (dict(model="LLaMA2-13B", **cfg("QLLM","4","4","✗")), "1.7 9.09 70.5 48.5 34.4 62.8 55.4 - 54.3"),
    (dict(model="LLaMA2-13B", **cfg("DuQuant","4","4","✗")), "3.2 5.33 77.3 56.2 42.2 73.7 65.4 63.4 63.8"),
    (dict(model="LLaMA2-13B", **cfg("QuaRot+GPTQ","4","4","✓")), "0+0.4 5.30 78.1 74.2 46.4 76.5 70.4 78.3 70.6"),
    (dict(model="LLaMA2-13B", **cfg("QuaRot+GPTAQ","4","4","✓")), "0+0.5 5.17 78.7 74.8 47.4 77.5 70.1 78.8 71.2"),
    (dict(model="LLaMA2-13B", **cfg("SpinQuant+GPTQ","4","4","✗")), "4.0+0.4 5.20 78.2 75.3 47.3 76.9 67.7 77.1 70.7"),
    (dict(model="LLaMA2-13B", **cfg("SpinQuant+GPTAQ","4","4","✗")), "4.0+0.5 5.19 78.9 75.6 48.8 77.3 71.0 77.7 71.5"),
    (dict(model="LLaMA2-70B", **cfg("FP16","16","16","✓")), "- 3.32 82.7 81.0 57.3 83.8 78.0 83.8 77.8"),
    (dict(model="LLaMA2-70B", **cfg("OmniQuant","4","4","✗")), "15 41.1 53.0 31.2 23.9 33.9 52.0 - 38.8"),
    (dict(model="LLaMA2-70B", **cfg("QLLM","4","4","✗")), "9.3 7.00 74.3 50.6 37.2 71.6 59.4 - 58.6"),
    (dict(model="LLaMA2-70B", **cfg("DuQuant","4","4","✗")), "15 3.76 79.8 59.8 46.8 79.4 74.1 73.1 68.8"),
    (dict(model="LLaMA2-70B", **cfg("QuaRot+GPTQ","4","4","✓")), "0.1+1.8 3.71 81.6 79.7 55.6 81.8 76.6 81.5 76.1"),
    (dict(model="LLaMA2-70B", **cfg("QuaRot+GPTAQ","4","4","✓")), "0.1+2.7 3.69 82.4 79.0 55.9 82.1 76.8 82.3 76.4"),
    (dict(model="LLaMA2-70B", **cfg("SpinQuant+GPTQ","4","4","✗")), "28+1.8 3.68 82.0 79.0 55.6 82.3 76.5 82.6 76.3"),
    (dict(model="LLaMA2-70B", **cfg("SpinQuant+GPTAQ","4","4","✗")), "28+2.7 3.67 82.0 79.3 55.4 82.4 76.4 82.7 76.4"),
])
def weight_only(model,method):
    if method=="FP16":
        return dict(model=model,method=method,weight_bits="16")
    return dict(model=model,method=method,weight_bits="3",group_size="128",format="Symmetric",calibration="128 C4 examples")
table(8, "Table 3", [wiki,dict(benchmark="C4",metric="perplexity",direction="lower")]+accuracy(names+["OBQA","SiQA"]), [
    (weight_only("LLaMA3-8B-Instruct","FP16"), "7.21 11.39 81.2 79.3 55.0 79.2 73.7 84.1 43.2 32.9 66.1"),
    (weight_only("LLaMA3-8B-Instruct","AWQ"), "10.47 16.77 76.7 71.1 46.3 72.5 70.3 80.9 39.8 32.9 61.3"),
    (weight_only("LLaMA3-8B-Instruct","GPTQ"), "9.04 14.01 78.1 72.0 48.0 74.0 72.5 81.4 41.6 32.8 62.5"),
    (weight_only("LLaMA3-8B-Instruct","GPTAQ"), "8.86 13.84 78.7 77.2 50.6 74.9 71.6 83.2 41.6 32.9 63.8"),
    (weight_only("LLaMA2-7B","FP16"), "5.47 7.26 79.1 74.5 46.3 76.0 69.0 77.7 44.2 32.9 62.5"),
    (weight_only("LLaMA2-7B","AWQ"), "6.75 8.98 76.4 67.2 42.1 71.8 67.6 69.1 40.6 33.8 58.6"),
    (weight_only("LLaMA2-7B","GPTQ"), "6.88 14.02 76.6 65.0 38.5 67.5 67.6 72.4 41.2 33.5 57.8"),
    (weight_only("LLaMA2-7B","GPTAQ"), "6.59 8.39 78.0 68.6 42.2 72.9 65.7 72.2 40.2 33.1 59.1"),
    (weight_only("LLaMA2-13B","FP16"), "4.88 6.72 80.5 77.5 49.2 79.4 72.2 80.6 45.2 33.2 64.7"),
    (weight_only("LLaMA2-13B","AWQ"), "5.49 7.57 78.6 74.4 43.1 76.2 71.9 77.7 44.4 32.8 62.4"),
    (weight_only("LLaMA2-13B","GPTQ"), "5.42 7.36 79.7 75.0 47.3 75.6 71.4 79.6 43.8 32.9 63.1"),
    (weight_only("LLaMA2-13B","GPTAQ"), "5.41 7.33 79.6 76.1 48.5 76.3 72.0 81.8 43.2 33.1 63.8"),
])
table(8, "Table 4", [dict(model="EVA-02",benchmark="ImageNet",metric="top-1 accuracy",direction="higher"),
       dict(model="LLaMA3.1-405B",**wiki)], [
    (cfg("Pretrained","16","16"),"90.05 1.44"),
    (cfg("RTN","4","4","✓"),"85.72 17.4"),
    (cfg("GPTQ","4","4","✓"),"86.48 5.82"),
    (cfg("GPTAQ","4","4","✓"),"88.30 3.48"),
],hardware="A100")
table(8, "Table 5", [wiki,quality[-1]], [
    (dict(method="RTN",protocol="No correction"),"9.91 65.5"),
    (dict(method="GPTQ",protocol="Error term"),"7.80 67.1"),
    (dict(method="GPTAQ′",protocol="Weight term"),"7.97 69.0"),
    (dict(method="GPTAQ",protocol="Both terms"),"7.36 69.6"),
], model="LLaMA3-8B",weight_bits="4",activation_bits="4")
table(9, "Table 6", quality, [
    (dict(model="LLaMA3-8B", protocol="-", **cfg("FP16","16","16")), "6.44 80.7 77.7 53.7 79.1 73.2 81.1 74.3"),
    (dict(model="LLaMA3-8B", protocol="W→A", **cfg("QuaRot+GPTQ","4","4")), "7.80 75.0 70.5 43.5 73.9 66.3 73.2 67.1"),
    (dict(model="LLaMA3-8B", protocol="W→A", **cfg("QuaRot + GPTAQ","4","4")), "7.68 78.2 73.8 45.8 74.3 68.4 74.6 69.2"),
    (dict(model="LLaMA3-8B", protocol="A→W", **cfg("QuaRot+GPTQ","4","4")), "7.78 76.3 72.3 45.3 73.8 67.7 75.8 68.6"),
    (dict(model="LLaMA3-8B", protocol="A→W", **cfg("QuaRot + GPTAQ","4","4")), "7.36 78.2 72.7 44.8 75.4 69.1 77.5 69.6"),
    (dict(model="LLaMA2-7B", protocol="-", **cfg("FP16","16","16")), "5.47 79.0 74.6 46.5 76.0 68.9 77.7 70.5"),
    (dict(model="LLaMA2-7B", protocol="W→A", **cfg("QuaRot+GPTQ","4","4")), "6.00 77.2 70.4 42.6 73.0 65.7 74.5 67.2"),
    (dict(model="LLaMA2-7B", protocol="W→A", **cfg("QuaRot + GPTAQ","4","4")), "5.95 77.3 70.6 42.5 73.7 66.5 75.5 67.7"),
    (dict(model="LLaMA2-7B", protocol="A→W", **cfg("QuaRot+GPTQ","4","4")), "6.00 76.7 72.0 42.4 73.1 65.8 75.1 67.5"),
    (dict(model="LLaMA2-7B", protocol="A→W", **cfg("QuaRot + GPTAQ","4","4")), "5.85 77.3 70.6 43.7 73.6 67.6 75.8 68.1"),
])
coverage("All main-body Tables 1–6. Rotation plus quantization hours retained as printed expressions. Table 1 and Table 2 report different LLaMA3-8B baseline perplexities. Table 4 prints 3.48 for GPTAQ on LLaMA3.1-405B while the prose says 4.32. Figures and appendices excluded.")
