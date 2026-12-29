# ICLR 2024 archive, LQ-LoRA. The 70B MMLU/TruthfulQA entries follow the printed header order.
base=dict(method="Uncompressed",weight_bits="16")
lq=dict(method="LQ-LoRA (2.75-bits, 64-rank, Fisher)",mixed_precision="Mixed allocation, NF-8 low-rank components after training",training="Two C4 partitions and WikiText-2, sequence length 2048")
rows=[(dict(method="Full FT",weight_bits="16"),"88.5"),(dict(method="QLoRA 3-bit",weight_bits="3",effective_bits="3.127"),"86.1")]
for method,vals in [("QLoRA (ILP)","75.4 80.7 85.5 86.1"),("LQ-LoRA","85.7 87.1 87.3 88.1"),("LQ-LoRA (Fisher)","87.3 86.4 87.3 88.3")]:
    for budget,v in zip(["2.5","2.75","3.0","3.25"],vals.split()):
        rows.append((dict(method=method,mixed_precision="target bits "+budget,calibration="C4 masked LM Fisher" if "Fisher" in method else None),v))
table(7,"Table 1",[dict(benchmark="GLUE")],rows,model="RoBERTa-Large",metric="mean across tasks",direction="higher",protocol="Five fine-tuning epochs for MNLI and QQP")
for size,effective,results,leader in [
    ("7B","2.95",["6.97 5.47","8.40 6.66","7.89 6.29","7.84 6.24","7.75 6.03","12.72 9.62","7.60 5.67"],
     ["53.2 78.6 39.0 46.6 73.6 14.9 51.0","49.8 75.9 39.3 43.0 72.4 7.4 48.0"]),
    ("70B","2.85",["5.52 3.31","6.02 3.97","5.85 3.85","- -","5.85 3.78","7.88 6.11","5.88 3.65"],
     ["67.2 87.3 44.8 69.6 83.7 53.7 67.7","65.8 86.2 44.5 66.9 83.2 45.6 65.3"])]:
    model="LLaMA-2-"+size
    configuration=dict(lq,effective_bits=effective)
    copied="Dagger indicates Shao et al. (2023)."
    variants=[dict(base,effective_bits="16",notes=copied)]+[dict(method=m,weight_bits="3",group_size="128",effective_bits="3.15",notes=copied)
        for m in ["RTN","GPTQ","AWQ","OmniQuant"]]+[dict(method="OmniQuant",weight_bits="2",group_size="64",effective_bits="2.28",notes=copied),configuration]
    table(8,"Table 2",[dict(benchmark=t) for t in ["C4","WikiText-2"]],list(zip(variants,results)),model=model,metric="perplexity",direction="lower",protocol="Subset per §4.2")
    table(8,"Table 3",[dict(benchmark=t) for t in ["ARC","HellaSwag","MMLU","TruthfulQA","Winogrande","GSM8K","Average"]],list(zip([base,configuration],leader)),
          model=model,metric="Open LLM benchmark score",direction="higher",evaluator="Eleuther AI Language Model Evaluation Harness",protocol="HuggingFace Open LLM Leaderboard, zero/few-shot",notes="Preserves printed column order, including 70B MMLU and TruthfulQA.")
table(9,"Table 4",[dict(benchmark="C4"),dict(benchmark="WikiText")],[
    (dict(method=m,protocol="LoRA rank "+r),v) for m,vv in [("QLoRA",["8.21 6.75","8.21 6.76","8.21 6.76"]),("LQ-LoRA",["8.02 6.61","7.93 6.51","7.84 6.46"])] for r,v in zip(["32","64","128"],vv)],
    model="LLaMA-2-7b",metric="perplexity",direction="lower",weight_bits="3",format="NF-3",effective_bits="3.127",notes="Fixed configuration across all layers.")
coverage("Main-text task results in Tables 1–4. Excludes weight reconstruction errors, plots and memory prose. The archived ICLR text is distinct from other versions.")
