# BoA: Attention-aware Post-training Quantization without Backpropagation
gpu = "NVIDIA H100 80 GB"
timing = dict(benchmark="Quantization", metric="processing time", unit="h", direction="lower")
llama = [dict(model="LLaMA-"+m) for m in ["7B","13B","30B"]]
table(5, "Table 2", llama, [
    (dict(protocol="Without simultaneous head quantization"), "27.75 51.66 135.4"),
    (dict(protocol="Simultaneous head quantization"), "0.961 1.553 3.295"),
], method="BOA", **timing)
wiki = dict(benchmark="WikiText-2",split="test",metric="perplexity",direction="lower")
names = ["ARC-challenge","ARC-easy","BoolQ","HellaSwag","LAMBADA","OpenbookQA","PIQA","WinoGrande"]
cols = [wiki]+[dict(benchmark=b,shots="0",metric="accuracy",direction="higher") for b in names]
cols += [dict(benchmark=", ".join(names),shots="0",metric="average accuracy",direction="higher")]
def cfg(model,method,precision):
    result = dict(model=model,method=method.rstrip("∗†"),format=precision)
    if precision.startswith("INT"):
        result["weight_bits"]=precision[3:]
    elif precision=="FP16":
        result["weight_bits"]="16"
    elif precision=="W2A4KV4":
        result.update(weight_bits="2",activation_bits="4",kv_bits="4")
    if method.endswith("∗"):
        result["notes"]="LET deactivated for grouped-query attention"
    if method.startswith("BOA"):
        result["calibration"]="128 random WikiText-2 sequences of 2048 tokens"
        if method.endswith("†"):
            result["notes"]="Preceded by "+("SpinQuant" if precision=="W2A4KV4" else "QuaRot")
    return result
table(6, "Table 3", cols, [
    (cfg("LLaMA2-7B","Baseline","FP16"),"5.473 45.90 74.66 77.92 75.94 70.86 44.00 78.89 68.90 67.13"),
    (cfg("LLaMA2-7B","RTN","INT2"),"7.8e3 26.45 26.18 39.30 25.99 0.00 24.20 49.40 49.96 30.19"),
    (cfg("LLaMA2-7B","GPTQ","INT2"),"30.85 26.96 44.15 56.30 42.52 23.95 28.20 63.22 54.70 42.50"),
    (cfg("LLaMA2-7B","BOA","INT2"),"12.76 28.33 47.73 64.71 45.46 31.33 29.60 64.85 54.46 45.81"),
    (cfg("LLaMA2-7B","RTN","INT3"),"342.4 22.53 35.06 44.13 28.87 1.63 26.40 58.11 48.70 33.18"),
    (cfg("LLaMA2-7B","GPTQ","INT3"),"6.719 36.95 59.72 65.54 66.68 58.21 39.20 74.65 66.06 58.38"),
    (cfg("LLaMA2-7B","BOA","INT3"),"6.007 40.27 69.28 74.22 72.00 66.60 41.20 78.35 67.64 63.70"),
    (cfg("LLaMA2-13B","Baseline","FP16"),"4.885 49.06 77.65 80.49 79.38 73.41 45.80 80.69 72.22 69.84"),
    (cfg("LLaMA2-13B","RTN","INT2"),"5.7e3 27.47 26.89 37.95 25.97 0.00 25.20 49.08 48.38 30.12"),
    (cfg("LLaMA2-13B","GPTQ","INT2"),"35.08 21.76 35.31 61.96 35.22 19.41 28.80 57.29 52.88 39.08"),
    (cfg("LLaMA2-13B","BOA","INT2"),"18.33 29.78 46.30 62.23 49.30 29.33 27.60 63.33 52.64 45.06"),
    (cfg("LLaMA2-13B","RTN","INT3"),"227.2 23.98 28.75 49.24 28.51 4.46 24.40 53.26 50.75 32.92"),
    (cfg("LLaMA2-13B","GPTQ","INT3"),"9.790 34.81 62.12 67.06 55.57 47.61 37.00 73.18 61.33 54.84"),
    (cfg("LLaMA2-13B","BOA","INT3"),"5.833 43.52 69.28 78.93 74.71 65.22 35.20 77.42 62.51 63.35"),
    (cfg("LLaMA3-8B","Baseline","FP16"),"6.137 53.67 77.61 81.19 79.15 72.23 45.00 81.01 73.24 70.39"),
    (cfg("LLaMA3-8B","RTN","INT2"),"6.6e4 25.51 25.80 53.94 26.34 0.00 29.00 51.52 50.20 32.79"),
    (cfg("LLaMA3-8B","GPTQ","INT2"),"24.54 23.29 32.58 53.39 39.17 7.10 27.00 53.32 52.25 36.01"),
    (cfg("LLaMA3-8B","BOA","INT2"),"21.70 26.62 44.87 60.52 43.34 16.89 29.40 59.85 55.80 42.16"),
    (cfg("LLaMA3-8B","RTN","INT3"),"129.1 23.21 33.88 55.60 34.83 4.60 25.20 58.22 52.57 36.01"),
    (cfg("LLaMA3-8B","GPTQ","INT3"),"8.226 41.47 63.01 75.47 70.05 59.53 40.60 73.78 69.85 61.72"),
    (cfg("LLaMA3-8B","BOA","INT3"),"7.782 45.14 72.77 78.69 72.66 62.41 42.60 77.31 71.35 65.37"),
    (cfg("LLaMA3.2-1B","Baseline","FP16"),"13.15 38.14 63.26 69.51 60.78 54.38 34.60 74.37 59.51 56.82"),
    (cfg("LLaMA3.2-1B","RTN","INT2"),"6.3e4 26.96 25.59 41.53 26.05 0.01 26.40 51.52 50.59 31.08"),
    (cfg("LLaMA3.2-1B","GPTQ","INT2"),"538.9 25.26 26.64 37.83 26.41 0.22 27.60 51.41 48.46 30.48"),
    (cfg("LLaMA3.2-1B","BOA","INT2"),"312.2 25.09 26.85 40.06 27.17 1.42 27.00 51.96 51.07 31.33"),
    (cfg("LLaMA3.2-1B","RTN","INT3"),"1.9e3 25.60 26.94 54.13 29.90 0.58 27.00 52.18 49.17 33.19"),
    (cfg("LLaMA3.2-1B","GPTQ","INT3"),"112.0 24.06 39.48 53.85 31.07 13.85 27.80 60.07 49.33 37.44"),
    (cfg("LLaMA3.2-1B","BOA","INT3"),"26.43 30.63 55.26 59.97 48.33 31.95 29.60 66.65 53.99 47.05"),
    (cfg("LLaMA3.2-3B","Baseline","FP16"),"11.04 46.16 67.80 78.62 70.44 62.15 36.00 75.52 67.40 63.01"),
    (cfg("LLaMA3.2-3B","RTN","INT2"),"2.0e4 26.79 26.52 37.89 25.93 0.00 30.80 50.92 49.09 30.99"),
    (cfg("LLaMA3.2-3B","GPTQ","INT2"),"98.19 24.83 27.78 52.32 33.83 4.38 28.60 52.23 51.14 34.39"),
    (cfg("LLaMA3.2-3B","BOA","INT2"),"54.64 25.77 35.48 57.52 35.63 14.42 29.00 56.96 53.43 38.53"),
    (cfg("LLaMA3.2-3B","RTN","INT3"),"882.6 26.37 27.86 45.87 37.04 1.44 26.00 53.92 48.46 33.37"),
    (cfg("LLaMA3.2-3B","GPTQ","INT3"),"46.14 28.92 37.63 44.01 39.27 18.76 28.60 61.64 54.70 39.19"),
    (cfg("LLaMA3.2-3B","BOA","INT3"),"13.64 42.32 66.12 77.52 64.46 54.18 35.20 72.69 62.51 59.38"),
], protocol="Weight-only without transformation",hardware=gpu)
mem = dict(benchmark="Quantization",metric="memory cost",direction="lower",unit="GB")
table(7, "Table 4", [{**m,**d} for d in [mem,wiki] for m in llama], [
    (dict(method="GPTQ"), "4.426 5.872 8.271 19.63 34.63 9.770"),
    (dict(method="BOA"), "9.550 16.56 32.79 10.28 8.309 6.669"),
    (dict(method="Relaxed BOA",notes="Attention-aware Hessians for query and key only"), "6.446 8.397 11.55 10.53 8.700 7.007"),
], hardware=gpu)
table(7, "Table 5", llama, [
    (dict(method="GPTQ",training="One-shot"),"0.12 0.20 0.43"),
    (dict(method="OmniQuant",training="Gradient-based"),"1.83 3.32 7.66"),
    (dict(method="AffineQuant",training="Gradient-based"),"4.32 8.41 21.4"),
    (dict(method="DuQuant+LWC",training="Gradient-based"),"1.22 2.08 4.55"),
    (dict(method="BOA",training="One-shot"),"0.96 1.55 3.30"),
], hardware=gpu, **timing)
table(8, "Table 6", cols, [
    (cfg("LLaMA2-7B","Baseline","FP"),"5.473 45.90 74.66 77.92 75.94 70.86 44.00 78.89 68.90 67.13"),
    (cfg("LLaMA2-7B","OmniQuant","INT2"),"21.85 25.17 36.91 61.80 38.38 5.80 28.40 57.40 49.49 37.92"),
    (cfg("LLaMA2-7B","AffineQuant","INT2"),"91.19 23.46 29.17 40.03 27.44 0.16 22.20 54.13 51.78 31.05"),
    (cfg("LLaMA2-7B","QuaRot-RTN","INT2"),"1.1e4 27.22 26.05 37.83 26.19 0.01 25.60 50.54 48.70 30.27"),
    (cfg("LLaMA2-7B","QuaRot-GPTQ","INT2"),"22.05 22.27 36.24 61.99 33.54 20.63 28.60 56.75 51.78 38.98"),
    (cfg("LLaMA2-7B","DuQuant","INT2"),"1.6e4 26.62 25.72 39.08 26.06 0.00 22.20 49.73 50.12 29.94"),
    (cfg("LLaMA2-7B","DuQuant + LWC","INT2"),"46.27 23.12 28.96 44.04 29.60 2.41 27.40 53.70 49.17 32.30"),
    (cfg("LLaMA2-7B","BOA†","INT2"),"10.42 29.69 54.84 64.37 52.03 46.54 33.60 67.52 59.43 51.00"),
    (cfg("LLaMA2-13B","Baseline","FP"),"4.885 49.06 77.65 80.49 79.38 73.41 45.80 80.69 72.22 69.84"),
    (cfg("LLaMA2-13B","OmniQuant","INT2"),"12.92 26.71 46.00 63.64 51.19 16.93 31.40 64.64 52.64 44.14"),
    (cfg("LLaMA2-13B","AffineQuant","INT2"),"9.415 26.96 49.83 63.15 52.40 26.58 33.60 64.47 53.83 46.35"),
    (cfg("LLaMA2-13B","QuaRot-RTN","INT2"),"7.9e3 27.22 26.26 37.83 25.74 0.00 24.00 49.02 49.17 29.91"),
    (cfg("LLaMA2-13B","QuaRot-GPTQ","INT2"),"9.593 31.66 56.52 63.15 48.81 36.93 32.60 66.05 60.38 49.51"),
    (cfg("LLaMA2-13B","DuQuant","INT2"),"1.4e4 28.33 26.64 44.43 26.12 0.00 25.00 50.16 49.57 31.28"),
    (cfg("LLaMA2-13B","DuQuant + LWC","INT2"),"10.40 28.50 46.51 63.70 52.79 25.24 30.80 65.13 54.14 45.85"),
    (cfg("LLaMA2-13B","BOA†","INT2"),"8.237 35.49 63.97 71.28 58.36 56.25 35.40 71.82 62.75 56.92"),
    (cfg("LLaMA3-8B","Baseline","FP"),"6.137 53.67 77.61 81.19 79.15 72.23 45.00 81.01 73.24 70.39"),
    (cfg("LLaMA3-8B","OmniQuant∗","INT2"),"955.8 22.78 28.24 37.83 26.18 0.00 27.20 52.83 49.01 30.51"),
    (cfg("LLaMA3-8B","AffineQuant∗","INT2"),"1.1e3 23.46 27.31 37.86 26.04 0.00 26.80 52.12 51.22 30.60"),
    (cfg("LLaMA3-8B","QuaRot-RTN","INT2"),"3.5e5 26.19 25.21 39.02 26.86 0.00 28.60 50.38 49.41 30.71"),
    (cfg("LLaMA3-8B","QuaRot-GPTQ","INT2"),"18.28 28.33 46.68 64.10 45.04 29.49 29.20 62.08 55.25 45.02"),
    (cfg("LLaMA3-8B","DuQuant","INT2"),"1.4e6 25.00 25.34 47.37 26.68 0.00 29.80 51.96 48.93 31.89"),
    (cfg("LLaMA3-8B","DuQuant + LWC","INT2"),"2.6e4 24.40 26.68 38.26 25.30 0.00 29.20 49.67 52.01 30.69"),
    (cfg("LLaMA3-8B","BOA†","INT2"),"15.24 30.38 54.42 68.17 49.17 39.89 34.20 65.94 60.14 50.29"),
    (cfg("LLaMA3.2-1B","Baseline","FP"),"13.15 38.14 63.26 69.51 60.78 54.38 34.60 74.37 59.51 56.82"),
    (cfg("LLaMA3.2-1B","OmniQuant∗","INT2"),"302.3 22.01 31.69 37.95 27.64 0.14 25.60 54.95 50.12 31.26"),
    (cfg("LLaMA3.2-1B","AffineQuant∗","INT2"),"268.3 22.44 31.61 37.83 27.75 0.12 26.00 54.30 49.88 31.24"),
    (cfg("LLaMA3.2-1B","QuaRot-RTN","INT2"),"2.6e5 26.62 25.84 38.75 26.75 0.00 28.20 51.09 51.07 31.04"),
    (cfg("LLaMA3.2-1B","QuaRot-GPTQ","INT2"),"54.28 22.18 34.01 56.39 31.90 14.65 24.80 56.91 50.59 36.43"),
    (cfg("LLaMA3.2-1B","DuQuant","INT2"),"4.9e4 25.51 25.97 39.94 26.17 0.00 29.80 48.97 49.64 30.75"),
    (cfg("LLaMA3.2-1B","DuQuant + LWC","INT2"),"9.3e3 28.16 25.38 37.89 25.27 0.00 26.60 50.49 49.57 30.42"),
    (cfg("LLaMA3.2-1B","BOA†","INT2"),"40.86 24.06 39.77 58.20 34.62 16.79 26.20 57.07 52.64 38.67"),
    (cfg("LLaMA3.2-3B","Baseline","FP"),"11.04 46.16 67.80 78.62 70.44 62.15 36.00 75.52 67.40 63.01"),
    (cfg("LLaMA3.2-3B","OmniQuant∗","INT2"),"273.4 23.38 31.82 56.42 29.35 0.28 27.80 56.15 51.07 34.53"),
    (cfg("LLaMA3.2-3B","AffineQuant∗","INT2"),"282.2 22.35 32.87 47.28 29.44 0.25 28.20 56.26 48.38 33.13"),
    (cfg("LLaMA3.2-3B","QuaRot-RTN","INT2"),"2.3e4 26.19 24.49 47.09 26.55 0.00 30.40 51.74 48.30 31.85"),
    (cfg("LLaMA3.2-3B","QuaRot-GPTQ","INT2"),"52.18 23.98 36.95 60.92 34.68 19.24 27.40 57.67 52.49 39.17"),
    (cfg("LLaMA3.2-3B","DuQuant","INT2"),"7.7e4 25.17 25.55 41.10 26.01 0.00 28.40 51.47 50.28 31.00"),
    (cfg("LLaMA3.2-3B","DuQuant + LWC","INT2"),"770.9 23.63 26.64 38.20 26.32 0.03 26.20 51.74 51.70 30.56"),
    (cfg("LLaMA3.2-3B","BOA†","INT2"),"33.40 27.30 45.66 65.87 40.86 24.57 29.00 61.37 56.27 43.86"),
], protocol="Transformed, weight-only",hardware=gpu)
table(9, "Table 7", cols, [
    (cfg("LLaMA2-7B","Baseline","FP16"),"5.473 45.90 74.66 77.92 75.94 70.86 44.00 78.89 68.90 67.13"),
    (cfg("LLaMA2-7B","OmniQuant","W2A4KV4"),"1.0e5 26.88 26.30 39.02 25.57 0.00 25.60 48.42 50.51 30.29"),
    (cfg("LLaMA2-7B","AffineQuant","W2A4KV4"),"NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN"),
    (cfg("LLaMA2-7B","SpinQuant-RTN","W2A4KV4"),"23.23 25.51 34.01 62.20 32.09 14.48 26.00 55.17 50.91 37.55"),
    (cfg("LLaMA2-7B","SpinQuant-GPTQ","W2A4KV4"),"24.29 22.95 36.74 59.88 32.83 13.81 26.20 56.64 51.30 37.54"),
    (cfg("LLaMA2-7B","DuQuant","W2A4KV4"),"6.4e3 28.41 26.73 38.01 25.65 0.00 26.00 48.48 51.62 30.61"),
    (cfg("LLaMA2-7B","DuQuant + LWC","W2A4KV4"),"16.35 24.91 37.33 61.99 41.46 10.54 28.20 58.71 53.28 39.55"),
    (cfg("LLaMA2-7B","BOA†","W2A4KV4"),"11.80 26.79 49.20 63.09 48.05 37.76 30.80 63.55 57.85 47.14"),
    (cfg("LLaMA2-13B","Baseline","FP16"),"4.885 49.06 77.65 80.49 79.38 73.41 45.80 80.69 72.22 69.84"),
    (cfg("LLaMA2-13B","OmniQuant","W2A4KV4"),"3.8e3 26.88 26.30 37.83 25.48 0.00 23.60 48.20 49.96 29.78"),
    (cfg("LLaMA2-13B","AffineQuant","W2A4KV4"),"1.2e3 26.62 27.19 37.83 26.37 0.00 24.60 48.80 49.17 30.07"),
    (cfg("LLaMA2-13B","SpinQuant-RTN","W2A4KV4"),"11.71 26.96 40.61 63.12 44.54 29.64 29.20 60.88 53.67 43.58"),
    (cfg("LLaMA2-13B","SpinQuant-GPTQ","W2A4KV4"),"15.54 23.55 41.29 62.17 35.76 16.50 29.80 59.52 51.54 40.02"),
    (cfg("LLaMA2-13B","DuQuant","W2A4KV4"),"6.4e3 28.41 26.73 38.01 25.65 0.00 26.00 48.48 51.62 30.61"),
    (cfg("LLaMA2-13B","DuQuant + LWC","W2A4KV4"),"16.35 24.91 37.33 61.99 41.46 10.54 28.20 58.71 53.28 39.55"),
    (cfg("LLaMA2-13B","BOA†","W2A4KV4"),"8.974 31.74 55.98 64.80 56.22 49.18 34.40 68.44 59.27 52.50"),
    (cfg("LLaMA3-8B","Baseline","FP16"),"6.137 53.67 77.61 81.19 79.15 72.23 45.00 81.01 73.24 70.39"),
    (cfg("LLaMA3-8B","OmniQuant∗","W2A4KV4"),"3.2e5 25.85 25.46 38.26 25.35 0.00 26.80 51.58 49.09 30.30"),
    (cfg("LLaMA3-8B","AffineQuant∗","W2A4KV4"),"NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN"),
    (cfg("LLaMA3-8B","SpinQuant-RTN","W2A4KV4"),"31.27 24.40 33.50 62.14 36.01 19.99 27.40 56.69 52.80 39.12"),
    (cfg("LLaMA3-8B","SpinQuant-GPTQ","W2A4KV4"),"29.60 22.18 34.89 58.23 35.07 13.42 27.20 55.88 51.22 37.26"),
    (cfg("LLaMA3-8B","DuQuant","W2A4KV4"),"5.4e5 27.30 24.62 50.67 26.49 0.00 28.20 50.82 50.59 32.34"),
    (cfg("LLaMA3-8B","DuQuant + LWC","W2A4KV4"),"4.1e4 25.60 26.09 37.86 25.55 0.00 25.60 51.36 49.25 30.16"),
    (cfg("LLaMA3-8B","BOA†","W2A4KV4"),"18.23 28.92 48.86 62.54 44.62 29.38 28.80 62.79 54.22 45.02"),
    (cfg("LLaMA3.2-1B","Baseline","FP16"),"13.15 38.14 63.26 69.51 60.78 54.38 34.60 74.37 59.51 56.82"),
    (cfg("LLaMA3.2-1B","OmniQuant∗","W2A4KV4"),"7.0e3 24.83 26.26 37.98 25.59 0.00 27.60 49.84 50.75 30.36"),
    (cfg("LLaMA3.2-1B","AffineQuant∗","W2A4KV4"),"NaN NaN NaN NaN NaN NaN NaN NaN NaN NaN"),
    (cfg("LLaMA3.2-1B","SpinQuant-RTN","W2A4KV4"),"110.6 22.61 32.07 52.14 28.59 4.08 28.20 52.83 49.49 33.75"),
    (cfg("LLaMA3.2-1B","SpinQuant-GPTQ","W2A4KV4"),"143.8 22.35 31.23 51.96 28.91 2.91 26.20 53.32 51.85 33.59"),
    (cfg("LLaMA3.2-1B","DuQuant","W2A4KV4"),"5.6e4 26.62 24.71 41.74 26.16 0.01 28.20 48.80 50.51 30.84"),
    (cfg("LLaMA3.2-1B","DuQuant + LWC","W2A4KV4"),"8.5e3 28.07 26.01 38.26 25.84 0.00 28.80 50.11 50.91 31.00"),
    (cfg("LLaMA3.2-1B","BOA†","W2A4KV4"),"77.05 22.61 36.66 57.22 32.13 8.07 25.80 55.55 50.99 36.13"),
    (cfg("LLaMA3.2-3B","Baseline","FP16"),"11.04 46.16 67.80 78.62 70.44 62.15 36.00 75.52 67.40 63.01"),
    (cfg("LLaMA3.2-3B","OmniQuant∗","W2A4KV4"),"6.6e3 27.82 25.00 38.35 25.43 0.00 28.00 52.18 49.80 30.82"),
    (cfg("LLaMA3.2-3B","AffineQuant∗","W2A4KV4"),"6.0e3 25.94 26.89 38.10 25.66 0.01 28.40 51.58 49.80 30.80"),
    (cfg("LLaMA3.2-3B","SpinQuant-RTN","W2A4KV4"),"51.19 24.83 31.48 45.32 29.90 11.05 27.80 55.17 50.20 34.47"),
    (cfg("LLaMA3.2-3B","SpinQuant-GPTQ","W2A4KV4"),"65.09 23.21 33.54 38.26 31.16 7.18 25.80 55.98 51.38 33.31"),
    (cfg("LLaMA3.2-3B","DuQuant","W2A4KV4"),"1.2e5 26.02 25.51 49.02 26.74 0.00 29.00 51.03 49.88 32.15"),
    (cfg("LLaMA3.2-3B","DuQuant + LWC","W2A4KV4"),"1.7e3 24.40 26.09 37.83 25.91 0.00 27.80 50.49 52.49 30.63"),
    (cfg("LLaMA3.2-3B","BOA†","W2A4KV4"),"37.12 27.99 37.67 59.30 37.91 15.81 27.40 57.73 52.41 39.53"),
], protocol="Transformed, weight and activation quantization",hardware=gpu)
coverage("Tables 2–7 include all main-body numerical results. Table 1 describes Hessian approximations. Table 6 prints FP for the baseline. Table 7 marks divergence with NaN. Distinct transformations and LET footnotes retained. Appendix settings and figures excluded.")
