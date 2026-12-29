# GuidedQuant: Large Language Model Quantization via Exploiting End Loss Guidance
models = ["Llama-2-7B","Llama-2-13B","Llama-2-70B"]
wiki = dict(benchmark="WikiText2",metric="perplexity",direction="lower")
four = "Context length 4096"
two = "Context length 2048"
table(1, "Table 1", [wiki], [
    (dict(method="Original",effective_bits="16",protocol=four), "5.12"),
    (dict(method="SqueezeLLM",effective_bits="2.01",protocol=four), "39.58"),
    (dict(method="LNQ (Ours)",effective_bits="2.01",protocol=four), "23.31"),
    (dict(method="LNQ + GQuant (Ours)",effective_bits="2.01",protocol=four), "8.83"),
    (dict(method="QTIP",effective_bits="2.00",protocol=four), "6.82"),
    (dict(method="QTIP + GQuant (Ours)",effective_bits="2.00",protocol=four), "6.11"),
    (dict(method="Original",weight_bits="16",protocol=two),"5.47"),
    (dict(method="SpinQuant",weight_bits="4",activation_bits="4",kv_bits="4",protocol=two),"5.95"),
    (dict(method="SpinQuant + GQuant (Ours)",weight_bits="4",activation_bits="4",kv_bits="4",protocol=two),"5.89"),
],model=models[0])
def panels(data,width):
    rows = []
    for method,raw in data:
        items=raw.split()
        assert len(items)==3*width
        for i,model in enumerate(models):
            bits,*scores=items[i*width:i*width+width]
            if bits=="-":
                continue
            cfg=dict(model=model,method=method,effective_bits=bits)
            if "Ours" in method:
                cfg["calibration"]="1024 RedPajama sentences of 4096 tokens"
            rows.append((cfg,scores))
    return rows
table(7, "Table 2", [dict(metric="throughput",direction="higher",unit="tokens/s")], panels([
    ("Original","16 67 16 OOM 16 OOM"),
    ("Uniform scalar","2.00 334 2.00 200 2.00 47"),
    ("Non-uniform scalar","2.01 347 2.01 203 2.01 47"),
    ("Vector","2.00 200 2.00 121 2.00 38"),
    ("Uniform scalar","3.00 260 3.00 150 3.00 OOM"),
    ("Non-uniform scalar","3.03 264 3.02 148 3.01 OOM"),
    ("Vector","3.00 176 3.00 103 3.00 OOM"),
    ("Uniform scalar","4.00 214 4.00 121 4.00 OOM"),
    ("Non-uniform scalar","4.05 209 4.04 116 4.03 OOM"),
    ("Vector","4.00 151 4.00 89 4.00 OOM"),
],2), benchmark="End-to-end inference",protocol="Single batch",hardware="RTX 4090 GPU")
corpora = [dict(benchmark=b,metric="perplexity",direction="lower",split="validation") for b in ["WikiText2","C4"]]
table(8, "Table 3", corpora, panels([
    ("Original","16 5.12 6.63 16 4.57 6.05 16 3.12 4.97"),
    ("QuIP","- - - 2.00 13.48 16.16 2.01 5.90 8.17"),
    ("SqueezeLLM","2.01 39.58 44.05 2.01 16.24 19.20 2.01 9.17 13.03"),
    ("GPTVQ 1D","2.03 51.87 47.33 2.03 9.53 12.62 2.03 6.03 8.44"),
    ("LNQ (Ours)","2.01 23.31 26.71 2.01 8.78 11.80 2.01 5.23 7.31"),
    ("LNQ + GuidedQuant (Ours)","2.01 8.83 11.15 2.01 7.26 9.17 2.01 5.04 7.04"),
    ("GPTQ","3.00 8.06 10.61 3.00 5.85 7.86 3.00 4.40 6.26"),
    ("QuIP","- - - 3.00 5.12 6.79 3.01 3.87 5.67"),
    ("SqueezeLLM","3.03 5.74 7.44 3.02 4.99 6.60 3.01 3.53 5.31"),
    ("GPTVQ 1D","3.03 6.17 8.02 3.03 5.13 6.76 3.03 3.55 5.35"),
    ("LNQ (Ours)","3.03 5.89 7.74 3.02 5.02 6.68 3.01 3.50 5.31"),
    ("LNQ + GuidedQuant (Ours)","3.03 5.57 7.22 3.02 4.91 6.49 3.01 3.47 5.27"),
    ("GPTQ","4.00 5.49 7.20 4.00 4.78 6.34 4.00 3.35 5.15"),
    ("QuIP","- - - 4.00 4.76 6.29 4.00 3.58 5.38"),
    ("SqueezeLLM","4.05 5.23 6.78 4.04 4.67 6.15 4.03 3.20 5.04"),
    ("GPTVQ 1D","4.06 5.27 6.83 4.06 4.67 6.17 4.03 3.20 5.04"),
    ("LNQ (Ours)","4.05 5.26 6.82 4.04 4.67 6.17 4.03 3.20 5.04"),
    ("LNQ + GuidedQuant (Ours)","4.05 5.21 6.75 4.04 4.65 6.14 4.03 3.20 5.03"),
],3), protocol=four+", weight-only scalar",training="Without end-to-end loss fine-tuning")
table(9, "Table 4", corpora, panels([
    ("Original","16 5.12 6.63 16 4.57 6.05 16 3.12 4.97"),
    ("GPTVQ 2D","2.13 10.66 12.81 2.13 7.55 9.82 2.13 5.06 7.09"),
    ("GPTVQ 4D","2.25 7.89 10.25 2.25 6.36 8.43 2.25 4.44 6.28"),
    ("QuIP#","2.00 8.22 11.01 2.00 6.06 8.07 2.00 4.16 6.01"),
    ("AQLM","2.02 6.59 8.54 2.19 5.37 7.16 2.07 3.94 5.72"),
    ("QTIP","2.00 6.82 8.96 2.00 5.52 7.39 2.00 3.87 5.69"),
    ("QTIP + GuidedQuant (Ours)","2.00 6.11 7.99 2.00 5.33 7.05 2.00 3.80 5.61"),
    ("GPTVQ 2D","3.13 5.63 7.32 3.13 4.87 6.45 3.13 3.38 5.18"),
    ("QuIP#","3.00 5.60 7.34 3.00 4.90 6.50 3.00 3.41 5.20"),
    ("AQLM","3.04 5.46 7.08 3.03 4.82 6.37 3.01 3.36 5.17"),
    ("QTIP","3.00 5.38 6.99 3.00 4.74 6.28 3.00 3.27 5.09"),
    ("QTIP + GuidedQuant (Ours)","3.00 5.28 6.87 3.00 4.71 6.22 3.00 3.25 5.08"),
    ("GPTVQ 2D","4.13 5.24 6.77 4.13 4.65 6.13 4.13 3.18 5.01"),
    ("QuIP#","4.00 5.22 6.79 4.00 4.65 6.15 4.00 3.18 5.02"),
    ("AQLM","4.04 5.21 6.75 3.94 4.65 6.14 4.14 3.19 5.03"),
    ("QTIP","4.00 5.17 6.71 4.00 4.62 6.10 4.00 3.16 5.00"),
    ("QTIP + GuidedQuant (Ours)","4.00 5.16 6.68 4.00 4.61 6.09 4.00 3.15 5.00"),
],3), protocol=four+", weight-only vector",training="Without end-to-end loss fine-tuning")
table(9, "Table 5", [dict(model=m,**wiki) for m in models], [
    (dict(method="Original",weight_bits="16"),"5.47 4.88 3.32"),
    (dict(method="QuaRot",weight_bits="4",activation_bits="4",kv_bits="4"), "6.08 5.39 3.80"),
    (dict(method="SpinQuant",weight_bits="4",activation_bits="4",kv_bits="4"), "5.95 5.24 3.71"),
    (dict(method="SpinQuant + GQuant (Ours)",weight_bits="4",activation_bits="4",kv_bits="4"), "5.89 5.19 3.71"),
    (dict(method="QuaRot",weight_bits="4",activation_bits="4",kv_bits="16"), "6.02 5.34 3.77"),
    (dict(method="SpinQuant",weight_bits="4",activation_bits="4",kv_bits="16"), "5.90 5.22 3.68"),
    (dict(method="SpinQuant + GQuant (Ours)",weight_bits="4",activation_bits="4",kv_bits="16"), "5.84 5.17 3.68"),
], protocol=two)
coverage("All main-body Tables 1–5. Table 1 summary repeats some later results. Table 2 OOM and published model-specific fractional bit counts retained. Blank QuIP panels omitted. Table 5 uses the shorter context. Supplemental tables and figures excluded.")
