# PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference
ppl = dict(benchmark="WikiText-2",metric="perplexity",direction="lower")
table(6, "Table 1", [dict(method=m,**ppl) for m in ["AWQ","GPTQ","Slim-LLM","AMQ","PolyQ"]] +
    [dict(method="PolyQ",benchmark="Bit distribution",metric="Share",split=x, unit="%") for x in ["2b","3b","4b","8b","16b"]],[
    (dict(model="Falcon-H1-3B"), "5.96 6.28 6.15 – 5.82 6.61 86.23 6.92 0.24 0.00"),
    (dict(model="Llama2-13B"), "5.29 5.75 5.03 5.68 4.88 4.08 92.33 3.42 0.16 0.01"),
    (dict(model="Qwen3-32B"), "8.23 10.75 10.00 11.29 7.66 11.93 77.82 9.68 0.56 0.01"),
],protocol="3-bit target",notes="AMQ does not support Falcon-H1-3B.")
table(7,"Table 2",[dict(protocol="Collapse point"),dict(protocol="First recovery point")],[
    (dict(model="Falcon-H1-3B",notes="Budget 2.0 to 2.1 bits."),"2.0×10^7 8.67"),
    (dict(model="Llama2-13B",notes="Budget 2.5 to 2.6 bits."),"44.78 5.96"),
    (dict(model="Qwen3-32B",notes="Budget 2.1 to 2.2 bits."),"1.4×10^5 11.39"),
],method="PolyQ",**ppl)
table(9,"Table 3",[dict(method="AWQ+T-MAC"),dict(method="PolyQ"),dict(method="PolyQ",metric="Overhead",unit="%")],[
    (dict(hardware="Ryzen 9 9950X"),"6.03 6.10 1.13"),
    (dict(hardware="Ryzen 7 7840U"),"2.77 2.80 0.80"),
    (dict(hardware="Intel N250"),"2.37 2.41 1.89"),
],model="Llama2-13B",benchmark="CPU execution",protocol="3-bit target",metric="Energy per token",unit="J/token",direction="lower")
coverage("Main Tables 1–3 including recovery-point perplexities. W3 fallback overhead and figures excluded.")
