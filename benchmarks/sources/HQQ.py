# Author article, without PDF page numbers.
llama=[('FP', '16', '5.18 13.5 4.63 25.6 OOM OOM'),
 ('BNB', '8', '5.22 7.9 4.67 14.4 3.17 68.15'),
 ('GPTQ_g128', '8', '5.19 7.8 4.63 14.8 3.12 74.87'),
 ('HQQ_g128', '8', '5.19 7.6 4.63 14 3.12 69.32'),
 ('BNB_g64', '4', '5.43 4.7 4.79 8.2 3.29 39.11'),
 ('GPTQ_g128', '4', '5.41 5 4.74 8.9 3.24 40'),
 ('GPTQ_g64', '4', '5.38 5 4.73 9.1 3.23 41.13'),
 ('AWQ_g128', '4', '5.32 4.6 4.71 8.2 3.21 35.78'),
 ('AWQ_g64', '4', '5.28 4.6 4.7 8.5 3.2 37.08'),
 ('HQQ_g128', '4', '5.35 4.6 4.74 7.9 3.21 35.97'),
 ('HQQ_g64', '4', '5.3 4.6 4.7 8.2 3.19 37.52'),
 ('GPTQ_g128', '3', '6.3 3.9 5.25 7 3.85 33.7'),
 ('GPTQ_g64', '3', '6.1 4 5.16 7.3 3.7 33.47'),
 ('HQQ_g128', '3', '6.2 3.8 5.15 6.8 3.58 30.11'),
 ('HQQ_g64', '3', '5.82 4.5 4.98 7.4 3.45 33.46'),
 ('GPTQ_g64', '2', 'nan 3.5 13 6 9.44 24.5'),
 ('HQQ_g32', '2', '15.61 3.5 7.63 5.9 4.82 24.2'),
 ('HQQ_g16', '2', '7.3 4.1 6.36 6.9 4.12 30.27'),
 ('HQQ_g16_s*', '2', '7.31 3.7 6.37 6.1 4.13 26.37')]
rows=[]
for name,bits,scores in llama:
    d=dict(method=name,weight_bits=bits)
    if "_g" in name:
        d.update(group_size=name.split("_g")[1].split("_")[0])
    if name.startswith("HQQ"):
        d.update(protocol="p=0.7, beta=1, kappa=1.01, 20 iterations with early stopping",
                 mixed_precision="8-bit ungrouped zero point"+(", 8-bit scales g128" if name.endswith("_s*") else ""))
    if name.startswith("GPTQ"):
        d.update(evaluator="AutoGPTQ")
    if name.startswith("AWQ"):
        d.update(evaluator="AutoAWQ")
    rows.append((d,scores))
metrics=[dict(benchmark="wikitext2",metric="perplexity"),dict(benchmark="model session",metric="runtime GPU memory",unit="GB",notes="Additional memory for predictions depends on sequence length.")]
table(None,"Llama-2 benchmark table",[dict(col,model="Llama-2-"+size) for size in ("7B","13B","70B") for col in metrics],
      rows,direction="lower")
vision=[('FP', '16', 'ViT-B-32', '0.764 0.941 0.664 0.896'),
 ('FP', '16', 'ViT-L-14', '0.82 0.964 0.731 0.93'),
 ('FP', '16', 'ViT-H-14', '0.841 0.973 0.772 0.949'),
 ('BNB', '8', 'ViT-B-32', '0.762 0.94 0.663 0.896'),
 ('HQQ', '8', 'ViT-B-32', '0.763 0.941 0.663 0.896'),
 ('BNB', '8', 'ViT-L-14', '0.82 0.964 0.731 0.93'),
 ('HQQ', '8', 'ViT-L-14', '0.82 0.964 0.731 0.93'),
 ('BNB', '8', 'ViT-H-14', '0.84 0.972 0.771 0.949'),
 ('HQQ', '8', 'ViT-H-14', '0.841 0.973 0.772 0.95'),
 ('BNB', '4', 'ViT-B-32', '0.733 0.925 0.608 0.859'),
 ('HQQ', '4', 'ViT-B-32', '0.75 0.933 0.639 0.881'),
 ('BNB', '4', 'ViT-L-14', '0.815 0.961 0.718 0.925'),
 ('HQQ', '4', 'ViT-L-14', '0.815 0.962 0.721 0.926'),
 ('BNB', '4', 'ViT-H-14', '0.837 0.971 0.766 0.947'),
 ('HQQ', '4', 'ViT-H-14', '0.839 0.973 0.769 0.948'),
 ('HQQ', '3', 'ViT-B-32', '0.664 0.881 0.481 0.753'),
 ('HQQ', '3', 'ViT-L-14', '0.799 0.954 0.689 0.909'),
 ('HQQ', '3', 'ViT-H-14', '0.831 0.969 0.755 0.943'),
 ('HQQ', '2', 'ViT-B-32', '0.318 0.551 0.04 0.106'),
 ('HQQ', '2', 'ViT-L-14', '0.731 0.917 0.559 0.815'),
 ('HQQ', '2', 'ViT-H-14', '0.808 0.96 0.716 0.924')]
cols=[dict(metric="top-"+k+" accuracy",protocol=pro,shots="0" if zero else None,
           prompt="OpenAI prompts, average template text features" if zero else None)
      for zero,pro in [(False,"Frozen backbone, linear Softmax classifier"),(True,"Zero-shot classifier")] for k in ("1","5")]
table(None,"ViT benchmark table",cols,[(dict(method=m,model="OpenCLIP "+model,weight_bits=b),scores) for m,b,model,scores in vision],
      benchmark="ImageNet",training="LAION pretraining",direction="higher",notes="All linear layers inside transformer blocks replaced in the quantized variants.")
coverage("Both numerical HTML tables in the original HQQ article. Includes all Llama-2, OpenCLIP and baseline columns. No page numbers exist. Interactive plot and narrative runtime comparisons not transcribed.")
