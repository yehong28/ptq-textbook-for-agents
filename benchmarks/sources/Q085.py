# Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization
table(7,"Table 4",[dict(method=m) for m in ["FP","SwitchBack","Per-tensor","Jetfire"]],[
    (dict(model="TRANSFORMER-BASE",benchmark="WMT 14 En-De",metric="BLEU",direction="higher"), "26.49 26.46 26.04 26.49"),
    (dict(model="DEIT-TINY",benchmark="ImageNet1K",metric="Top-1 accuracy",direction="higher"), "64.08 63.55 – 63.95"),
    (dict(model="DEIT-SMALL",benchmark="ImageNet1K",metric="Top-1 accuracy",direction="higher"), "73.43 72.80 – 73.31"),
    (dict(model="DEIT-BASE",benchmark="ImageNet1K",metric="Top-1 accuracy",direction="higher"), "75.67 75.62 – 76.03"),
    (dict(model="GPT2-BASE",benchmark="OpenWebText",metric="Validation loss",direction="lower"), "2.9074 3.0796 3.1638 2.8597"),
    (dict(model="GPT2-MEDIUM",benchmark="OpenWebText",metric="Validation loss",direction="lower"), "2.6612 2.9141 3.1795 2.4195"),
    (dict(model="GPT2-LARGE",benchmark="OpenWebText",metric="Validation loss",direction="lower"), "2.5993 3.0512 2.9775 2.4696"),
    (dict(model="GPT2-BASE",benchmark="GLUE",metric="Average accuracy",direction="higher"), "78.500.45 78.150.15 76.330.94 78.180.34"),
    (dict(model="GPT2-MEDIUM",benchmark="GLUE",metric="Average accuracy",direction="higher"), "82.000.50 80.030.15 79.190.22 81.600.26"),
    (dict(model="GPT2-LARGE",benchmark="GLUE",metric="Average accuracy",direction="higher"), "83.010.24 78.740.24 75.880.35 82.940.70"),
],notes="Dash indicates nonconvergence. GLUE mean and dispersion are juxtaposed in the source. Their concatenation is retained verbatim.")
table(7,"Table 5",[dict(model=m) for m in ["Swin-Tiny","Swin-Small","Swin-Base","ViT-Base","ViT-Large"]],[
    (dict(method="FP"),"77.55 80.39 80.45 83.45 85.72"),
    (dict(method="Jetfire"),"77.51 80.39 80.37 83.48 85.67"),
],benchmark="ImageNet1K",metric="Accuracy",direction="higher",notes="Swin pretraining and ViT fine-tuning.")
table(9,"Table 6",[dict(method=m,metric=f"{stage} acceleration") for stage in ["Forward","Backward","Overall"]
    for m in ["SwitchBack basic","Jetfire"]],[
    (dict(protocol="Hidden size 4096"), "1.50 1.32 1.18 1.46 1.27 1.42"),
    (dict(protocol="Hidden size 2048"), "1.53 1.29 1.24 1.41 1.32 1.37"),
    (dict(protocol="Hidden size 1024"), "0.94 0.97 1.14 1.11 1.07 1.07"),
],benchmark="End-to-end",model="GPT2",direction="higher",unit="×")
table(9,"Table 7",[dict(method=m,protocol=f"Batch {bs}") for bs in [1,2,4] for m in ["SwitchBack memory efficient","Jetfire"]],[
    (dict(model="GPT2 12 layers"), "1.19 1.33 1.14 1.31 1.11 1.29"),
    (dict(model="GPT2 24 layers"), "1.24 1.49 1.18 1.47 1.14 1.45"),
],benchmark="End-to-end",metric="Activation memory reduction ratio",direction="higher",unit="×")
coverage("Tables 4–7. Omits operation-level and kernel measurements.")
