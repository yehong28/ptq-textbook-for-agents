# Mind the Gap: A Practical Attack on GGUF Quantization
table(7,"Table 1",[dict(benchmark=b,metric=m) for b,m in [("HumanEval","Score"),("MBPP","Score"),("MMLU","Score"),("TQA","Informative")]],[
    (dict(method="Original clean baseline",format="FP32"),"37.9 41.8 65.9 52.3"),
],model="Llama3.1-8B",protocol="First task group, original clean model")
coverage("Table 1 unmodified reference model on general evaluation tasks only. Excludes targeted model variants and security outcomes. No clean quantized control shown in this panel.")
