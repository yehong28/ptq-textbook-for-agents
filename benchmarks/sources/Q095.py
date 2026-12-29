# RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression
table(8,"Figure 5 discussion",[dict(metric="Accuracy",unit="%",direction="higher")],[
    (dict(protocol="256 token budget, maximum length 109K"),"100"),
],method="RocketKV",model="Llama3.1-8B-Ins",benchmark="Needle-in-a-Haystack")
table(9,"Figure 7 discussion",[dict(hardware="A100",metric="Maximum end-to-end speedup",unit="×"),
    dict(hardware="H100",metric="Maximum end-to-end speedup",unit="×"),dict(metric="Maximum peak memory saving",unit="%")],[
    (dict(method="RocketKV"),"3.7 3.3 32.6"),
],model="Llama3.1-8B-Ins",benchmark="Decode efficiency vs Full-KV",format="FP16",direction="higher",
    protocol="Batch 1, gpt-fast, maxima over token budgets")
coverage("Main-text NIAH accuracy and efficiency maxima. No plotted point estimates or inferred bit savings.")
