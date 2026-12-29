# MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance
models = ["Qwen-MoE-14B", "DeepSeek-MoE-16B", "Mixtral-8x7B"]
names = ["MMLU","HumanEval","GSM8K","BoolQ","HellaSwag","OpenBookQA","MathQA"]
ppl = [dict(benchmark=b,metric="perplexity",direction="lower") for b in ["WikiText2","C4"]]
official = [dict(benchmark=b,metric="accuracy",direction="higher",evaluator="Official repository") for b in names[:3]]
other = [dict(benchmark=b,metric="accuracy",direction="higher",shots="0",evaluator="lm-evaluation-harness 0.4.4") for b in names[3:]]
avg = dict(benchmark=", ".join(names),metric="average accuracy",direction="higher")
def cfg(model,method,chat=False,three=False):
    d = dict(model=model,method=method)
    if method=="FP":
        return d
    d["weight_bits"]="3" if three else "4"
    if method.endswith("++"):
        d["notes"]="GPTQ per caption" if chat or three else "QuaRot+GPTQ"
    elif method.endswith("+"):
        d["notes"]="AWQ"
    elif not chat and not three:
        d["calibration"]="128 segments from WikiText2"
    return d
table(7, "Table 1", ppl+official+other+[avg], [
    (cfg(models[0], "FP"), "7.22 9.30 59.60 32.32 62.55 79.82 57.96 30.40 35.77 51.20"),
    (cfg(models[0], "RTN"), "10.83 12.49 48.10 14.63 16.07 72.11 51.42 25.80 30.08 36.89"),
    (cfg(models[0], "OMNIQUANT"), "7.67 9.98 56.30 31.71 52.39 78.20 56.58 29.40 33.63 48.31"),
    (cfg(models[0], "AWQ"), "8.59 10.93 51.63 20.73 36.77 71.96 54.78 30.40 31.39 42.52"),
    (cfg(models[0], "MOEQuant+"), "8.77 10.67 52.33 22.10 42.22 74.52 54.92 30.40 33.44 44.27"),
    (cfg(models[0], "GPTQ"), "8.00 10.99 53.70 20.73 22.82 73.52 52.70 29.40 28.27 40.16"),
    (cfg(models[0], "QUAROT+GPTQ"), "7.43 10.11 57.90 28.05 56.25 78.77 56.54 29.00 36.48 49.00"),
    (cfg(models[0], "MOEQuant++"), "7.55 9.62 58.30 29.87 58.38 78.04 56.87 30.20 35.50 49.59"),
    (cfg(models[1], "FP"), "6.51 9.04 44.60 26.83 20.16 72.72 58.06 32.20 31.49 40.86"),
    (cfg(models[1], "RTN"), "7.47 10.01 36.10 18.90 10.54 70.21 55.76 30.60 28.87 35.85"),
    (cfg(models[1], "OMNIQUANT"), "6.79 9.49 43.50 21.95 18.65 73.82 56.67 32.40 31.02 39.72"),
    (cfg(models[1], "AWQ"), "6.80 9.50 40.57 25.00 17.06 71.65 56.42 32.20 31.76 39.23"),
    (cfg(models[1], "MOEQuant+"), "6.94 9.32 41.20 25.00 18.90 71.98 56.79 32.12 31.82 39.68"),
    (cfg(models[1], "GPTQ"), "6.82 10.35 39.60 21.34 11.60 72.14 56.05 30.60 30.35 37.38"),
    (cfg(models[1], "QUAROT+GPTQ"), "6.66 9.39 40.60 22.56 19.18 72.17 57.03 30.60 30.95 39.01"),
    (cfg(models[1], "MOEQuant++"), "6.78 9.22 42.20 25.00 19.18 73.49 57.20 31.40 31.66 40.01"),
    (cfg(models[2], "FP"), "3.84 6.87 70.50 32.93 65.88 85.23 64.88 35.80 42.41 56.80"),
    (cfg(models[2], "RTN"), "5.41 8.13 62.20 28.05 27.90 80.85 61.73 32.20 37.35 47.18"),
    (cfg(models[2], "OMNIQUANT"), "4.19 7.20 68.10 34.75 57.01 84.13 63.03 33.00 41.91 54.56"),
    (cfg(models[2], "AWQ"), "5.01 7.98 62.75 25.00 38.67 79.97 62.11 33.60 38.43 48.64"),
    (cfg(models[2], "MOEQuant+"), "5.15 7.84 64.66 25.45 50.66 81.03 62.73 34.00 39.77 51.19"),
    (cfg(models[2], "GPTQ"), "4.84 8.08 64.30 24.39 42.15 83.03 58.50 32.00 37.52 48.84"),
    (cfg(models[2], "QUAROT+GPTQ"), "4.03 7.67 68.50 27.60 57.92 84.22 64.08 30.60 41.07 53.42"),
    (cfg(models[2], "MOEQuant++"), "4.12 7.34 69.60 32.15 61.79 84.98 64.05 33.60 42.95 55.58"),
])
table(8, "Table 2", official, [
    (cfg(models[0]+"-Chat", "FP", chat=True), "59.00 21.34 30.71"),
    (cfg(models[0]+"-Chat", "RTN", chat=True), "43.00 7.32 9.70"),
    (cfg(models[0]+"-Chat", "AWQ", chat=True), "52.06 12.20 17.74"),
    (cfg(models[0]+"-Chat", "MoEQuant+", chat=True), "53.22 18.92 22.34"),
    (cfg(models[0]+"-Chat", "GPTQ", chat=True), "51.30 10.98 16.22"),
    (cfg(models[0]+"-Chat", "QUAROT+GPTQ", chat=True), "57.30 15.24 26.08"),
    (cfg(models[0]+"-Chat", "MoEQuant++", chat=True), "58.00 21.95 29.11"),
    (cfg(models[1]+"-Chat", "FP", chat=True), "48.90 24.39 54.28"),
    (cfg(models[1]+"-Chat", "RTN", chat=True), "41.40 10.41 28.88"),
    (cfg(models[1]+"-Chat", "AWQ", chat=True), "46.33 18.90 39.88"),
    (cfg(models[1]+"-Chat", "MoEQuant+", chat=True), "46.80 19.20 47.42"),
    (cfg(models[1]+"-Chat", "GPTQ", chat=True), "43.80 32.93 35.78"),
    (cfg(models[1]+"-Chat", "QUAROT+GPTQ", chat=True), "46.60 13.41 47.08"),
    (cfg(models[1]+"-Chat", "MoEQuant++", chat=True), "47.60 21.95 48.97"),
])
table(8, "Table 3", [dict(method=m) for m in ["FP","GPTQ baseline","GPTQ + AGQ","GPTQ + EBSS","GPTQ + EBSS + AGQ"]], [
    (dict(model=models[0]), "51.20 49.00 49.02 49.21 49.59"),
    (dict(model=models[1]), "40.86 39.01 39.50 39.87 40.01"),
    (dict(model=models[2]), "56.80 53.42 54.24 55.15 55.58"),
], **avg)
table(8, "Table 4", [dict(benchmark="Expert routing frequency",metric="standard deviation",direction="lower"),avg], [
    (dict(method="FLOAT"), "- 40.86"),
    (dict(method="RTN"), "- 35.85"),
    (dict(method="Calibration comparison",calibration="WIKTEXT2"), "0.0427 39.01"),
    (dict(method="Calibration comparison",calibration="HUMANEVAL"), "0.0877 38.90"),
    (dict(method="Calibration comparison",calibration="GSM8K"), "0.0928 38.88"),
    (dict(method="EBSS",calibration="EBSS"), "0.0052 39.87"),
], model=models[1])
table(9, "Table 5", [avg], [
    (cfg(models[1], "FP", three=True), "40.86"),
    (cfg(models[1], "RTN", three=True), "20.17"),
    (cfg(models[1], "AWQ", three=True), "22.20"),
    (cfg(models[1], "MoEQuant+", three=True), "26.65"),
    (cfg(models[1], "QUAROT+GPTQ", three=True), "35.85"),
    (cfg(models[1], "MoEQuant++", three=True), "36.47"),
    (cfg(models[2], "FP", three=True), "56.80"),
    (cfg(models[2], "RTN", three=True), "18.64"),
    (cfg(models[2], "AWQ", three=True), "36.05"),
    (cfg(models[2], "MoEQuant+", three=True), "39.30"),
    (cfg(models[2], "QUAROT+GPTQ", three=True), "45.03"),
    (cfg(models[2], "MoEQuant++", three=True), "49.75"),
])
fp = dict(method="FP16",weight_bits="16")
quant = dict(method="MoEQuant",weight_bits="4")
speed = dict(metric="decoder speed",direction="higher",unit="tokens/s")
memory = dict(metric="memory",direction="lower",unit="GB")
table(9, "Table 6", [
    {**fp,**speed},{**quant,**speed},dict(metric="speedup",unit="×",direction="higher",**quant),
    {**fp,**memory},{**quant,**memory},dict(metric="memory saving",unit="×",direction="higher",**quant)
], [
    (dict(model=models[0]), "8.35 10.60 1.27 27.88 8.51 3.28"),
    (dict(model=models[1]), "20.81 24.45 1.17 32.23 9.87 3.27"),
    (dict(model=models[2]), "10.24 21.25 2.08 89.64 23.97 3.74"),
], benchmark="MoE decoder inference", hardware="Nvidia A6000 GPUs")
coverage("All six main-body tables. Table 2 prints only two chat models despite naming Mixtral in the caption. Double-plus denotes QuaRot+GPTQ in Table 1 and GPTQ in the captions to Tables 2 and 5. The Table 3 baseline label follows its caption. Figures and appendices excluded.")
