# Archived Super Weight submission. Percentages compare to different references.
ref=dict(method="FP16",format="FP16",weight_bits="16",activation_bits="16")
w8=dict(weight_bits="8",activation_bits="8",protocol="Simulation in FP16. Per-tensor weights and per-token activations for linear and attention BMM, §5.1")
naive=dict(w8,method="Naive W8A8")
ours=dict(w8,method="Ours (restore super activation)",calibration="data-free")
smooth=dict(w8,method="SmoothQuant",calibration="α = 0.85")
for page,locator,names,vals,methods in [
    (7,"Table 3","Llama-7B Llama-13B Llama-30B",[
        "5.68 7.08 5.09 6.61 4.10 5.98","5.83 7.23 5.20 6.71 4.32 6.14","5.71 7.12 5.13 6.64 4.20 6.06","5.74 7.14 5.15 6.66 4.22 6.08"],[ref,naive,smooth,ours]),
    (8,"Table 4","OLMo-1B OLMo-7B Mistral-7B",[
        "10.12 12.31 7.51 9.52 5.25 7.75","10.79 12.84 8.70 10.41 5.32 7.83","10.23 12.52 7.80 9.72 5.31 7.81"],[ref,naive,ours])]:
    table(page,locator,[dict(model=m,benchmark=b) for m in names.split() for b in ["WikiText-2","C4"]],
        list(zip(methods,vals)),metric="perplexity",direction="lower",notes="Archived ICLR 2025 submission. Parentheses in the paper measure relative improvement, not error bars.")
coverage("W8A8 perplexity in Tables 3 and 4, including FP16 and applicable baselines. No extraction of the relative improvement annotations, pruning diagnostics, plots or appendix.")
