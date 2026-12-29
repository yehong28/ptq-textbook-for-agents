# Activation-Guided Compensation, ICLR archive.
cols=[]
for method in ["FP reference","QuaRot","SmoothRot","SpinQuant","L2-SmoothRot"]:
    d=dict(method=method)
    if method=="FP reference":
        d.update(weight_bits="16",activation_bits="16")
    else:
        d.update(weight_bits="4",activation_bits="4",kv_bits="4",protocol="GPTAQ weight quantization")
    cols.append(dict(d,benchmark="WikiText-2",metric="perplexity",direction="lower"))
    cols.append(dict(d,benchmark="six-task mean",metric="average accuracy",direction="higher",shots="0"))
table(8,"Table 1",cols,[(dict(model=m),s) for m,s in [('Llama-7B', '5.67 69.39 6.12 66.17 6.13 66.16 6.19 66.18 6.09 66.67'),
 ('Llama-13B', '5.05 71.78 5.42 69.49 5.42 69.09 5.44 69.31 5.37 69.91'),
 ('Llama2-7B', '5.47 69.82 5.96 66.32 5.98 66.45 6.06 65.98 5.94 66.59'),
 ('Llama2-13B', '4.86 72.57 5.24 69.87 5.26 70.15 5.26 70.23 5.23 70.50'),
 ('Llama3-8B', '5.94 73.30 7.45 65.71 7.57 65.85 7.33 68.36 7.20 68.10'),
 ('Llama3.2-1B', '9.41 59.80 13.81 49.58 14.13 48.63 13.33 50.37 12.92 50.71'),
 ('Llama3.2-3B', '7.55 68.20 9.27 61.12 9.35 59.91 9.19 62.03 9.08 60.94'),
 ('Mistral-7B-v0.3', '5.35 73.73 5.73 70.55 5.77 69.80 5.74 71.17 5.71 71.00')]])
coverage("Table 1 across eight Llama and Mistral variants, aligned with a second text extraction. No reconstruction of task-level scores from averages. Ablations remain pending.")
