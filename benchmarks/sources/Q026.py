# I-BERT: Integer-only BERT Quantization
table(8,"Table 2",[dict(benchmark=k) for k in "MNLI-m MNLI-mm QQP QNLI SST-2 CoLA STS-B MRPC RTE Avg.".split()],[
    (dict(model="RoBERTa-Base",method="Baseline",format="FP32"), "87.8 87.4 90.4 92.8 94.6 61.2 91.1 90.9 78.0 86.0"),
    (dict(model="RoBERTa-Base",method="I-BERT",format="INT8"), "87.5 87.4 90.2 92.8 95.2 62.5 90.8 91.1 79.4 86.3"),
    (dict(model="RoBERTa-Large",method="Baseline",format="FP32"), "90.0 89.9 92.8 94.1 96.3 68.0 92.2 91.8 86.3 89.0"),
    (dict(model="RoBERTa-Large",method="I-BERT",format="INT8"), "90.4 90.3 93.0 94.5 96.4 69.0 92.2 93.0 87.0 89.5"),
],split="development",metric="GLUE score",direction="higher",notes="Average as reported. I-BERT uses INT8 matrix products and embeddings, INT32 nonlinear operations.")
table(8,"Table 3",[dict(protocol=f"SL {sl}, BS {bs}") for sl in [128,256] for bs in [1,2,4,8]]+[dict(protocol="Avg.")],[
    (dict(model="BERT-Base"),"2.42 3.36 3.39 3.31 3.11 2.96 2.94 3.15 3.08"),
    (dict(model="BERT-Large"),"3.20 4.00 3.98 3.81 3.19 3.51 3.37 3.40 3.56"),
],benchmark="BERT inference",metric="Latency speedup vs FP32",direction="higher",method="I-BERT",format="INT8",unit="×",hardware="Tesla T4")
table(8,"Table 4",[dict(benchmark=k) for k in "QNLI SST-2 MRPC RTE Avg.".split()],[
    (dict(method="I-BERT with GELU"), "94.4 96.3 92.6 85.9 92.3"),
    (dict(method="I-BERT with h-GELU"), "94.3 96.0 92.8 84.8 92.0"),
    (dict(method="I-BERT with i-GELU"), "94.5 96.4 93.0 87.0 92.7"),
],model="RoBERTa-Large",metric="Accuracy",direction="higher",unit="%")
coverage("Tables 2–4 including reported averages. Omits difference rows and function approximation errors.")
