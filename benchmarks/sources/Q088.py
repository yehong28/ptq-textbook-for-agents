# IM-Unpack: Training and Inference with Arbitrarily Low Precision Integers
llama=[dict(benchmark=b) for b in ["ARC-c","ARC-e","BoolQ","HellaSwag","PIQA","WinoGrande"]]
vit=[dict(model="ViT-"+x) for x in ["Tiny","Small","Base","Large","Huge"]]
table(3,"Table 1",llama,[
    (dict(method="Full-Precision",effective_bits="16"),"43.1 76.3 77.8 57.2 78.0 68.8"),
    (dict(method="GPTQ",effective_bits="4"),"37.4 72.7 73.3 54.9 77.9 67.9"),
    (dict(method="LLM-FP4",effective_bits="4"),"40.4 74.9 74.2 55.8 77.8 69.9"),
    (dict(method="QuIP",effective_bits="2"),"22.3 42.8 50.3 34.0 61.8 52.6"),
    (dict(method="RTN+HE",effective_bits="2.5",protocol="β=5"),"39.3 72.8 69.9 53.4 74.9 66.4"),
    (dict(method="RTN+HE",effective_bits="2.9",protocol="β=7"),"42.6 73.9 72.3 55.9 77.0 67.4"),
    (dict(method="RTN+HE",effective_bits="3.5",protocol="β=11"),"43.9 76.1 77.3 56.3 77.3 69.3"),
    (dict(method="RTN+HE",effective_bits="4.0",protocol="β=15"),"43.0 75.7 77.5 57.0 78.0 69.2"),
    (dict(method="RTN+HE",effective_bits="5.0",protocol="β=31"),"42.7 76.1 76.1 57.3 77.3 69.3"),
],model="LLaMA-7B",shots="0",metric="Zero-shot score",direction="higher",notes="Parameters only, Bits reports average storage per weight.")
table(3,"Table 1",vit,[
    (dict(method="Full-Precision",effective_bits="32"),"75.5 81.4 85.1 85.8 87.6"),
    (dict(method="PTQ4ViT",effective_bits="3"),"18.3 36.2 21.4 81.3 78.9"),
    (dict(method="RTN+HE",effective_bits="1.8",protocol="β=3"),"0.5 8.3 63.6 81.9 83.3"),
    (dict(method="RTN+HE",effective_bits="2.4",protocol="β=5"),"38.2 69.0 81.1 84.9 86.7"),
    (dict(method="RTN+HE",effective_bits="2.9",protocol="β=7"),"63.6 76.7 83.6 85.4 87.2"),
    (dict(method="RTN+HE",effective_bits="4.0",protocol="β=15"),"73.4 80.5 84.8 85.7 87.6"),
],benchmark="ImageNet",metric="Classification accuracy",direction="higher",notes="Parameters only, Bits reports average storage per weight.")
table(3,"Table 2",llama,[
    (dict(method="Full-Precision",format="BF16"),"43.1 76.3 77.8 57.2 78.0 68.8"),
    (dict(method="LLM.int8()",format="INT8‡"),"43.8 75.5 77.8 57.4 77.6 68.7"),
    (dict(method="SmoothQuant",format="INT8"),"37.4 74.4 74.0 55.0 77.5 69.6"),
    (dict(method="LLM-QAT",format="INT4"),"30.2 50.3 63.5 55.6 64.3 52.9"),
    (dict(method="LLM-FP4",format="FP4"),"33.6 65.9 64.2 47.8 73.5 63.7"),
    (dict(method="RTN",format="INT",protocol="β=5"),"39.3 72.8 69.9 53.4 74.9 66.4"),
    (dict(method="RTN",format="INT",protocol="β=7"),"42.6 73.9 72.3 55.9 77.0 67.4"),
    (dict(method="RTN",format="INT",protocol="β=11"),"43.9 76.1 77.3 56.3 77.3 69.3"),
    (dict(method="RTN",format="INT",protocol="β=15"),"43.0 75.7 77.5 57.0 78.0 69.2"),
    (dict(method="RTN",format="INT",protocol="β=31"),"42.7 76.1 76.1 57.3 77.3 69.3"),
],model="LLaMA-7B",shots="0",metric="Zero-shot score",direction="higher",notes="All linear layers. ‡ INT8 + FP16 outliers for LLM.int8().")
table(3,"Table 2",vit,[
    (dict(method="Full-Precision",format="FP32"),"75.5 81.4 85.1 85.8 87.6"),
    (dict(method="RTN",format="INT",protocol="β=5"),"3.9 36.9 78.7 83.6 85.3"),
    (dict(method="RTN",format="INT",protocol="β=7"),"41.0 70.9 82.8 84.9 86.7"),
    (dict(method="RTN",format="INT",protocol="β=15"),"71.4 79.8 84.6 85.6 87.5"),
],benchmark="ImageNet",metric="Classification accuracy",direction="higher",notes="All linear layers. ‡ INT8 + FP16 outliers for LLM.int8().")
table(3,"Table 3",llama,[
    (dict(method="Full-Precision",format="BF16"),"43.1 76.3 77.8 57.2 78.0 68.8"),
    (dict(method="RTN",format="INT",protocol="β=5"),"23.5 34.3 54.8 32.5 57.6 49.7"),
    (dict(method="RTN",format="INT",protocol="β=7"),"34.2 64.0 64.6 50.1 70.3 61.2"),
    (dict(method="RTN",format="INT",protocol="β=11"),"41.6 72.4 68.7 55.1 75.4 65.1"),
    (dict(method="RTN",format="INT",protocol="β=15"),"44.0 75.0 74.6 56.4 77.0 66.3"),
    (dict(method="RTN",format="INT",protocol="β=31"),"43.4 75.8 76.8 57.5 77.4 68.4"),
],model="LLaMA-7B",shots="0",metric="Zero-shot score",direction="higher",notes="All GEMMs. ∗ PTQ4ViT uses twin uniform quantization.")
table(3,"Table 3",vit,[
    (dict(method="Full-Precision",format="FP32"),"75.5 81.4 85.1 85.8 87.6"),
    (dict(method="FQ-ViT",format="INT8"),"- - 83.3 85.0 -"),
    (dict(method="I-ViT",format="INT8"),"- 81.3 84.8 - -"),
    (dict(method="PTQ4ViT",format="INT6∗"),"66.7 78.3 82.9 84.9 86.6"),
    (dict(method="APQ-ViT",format="INT4"),"17.6 48.0 41.4 - -"),
    (dict(method="RepQ-ViT",format="INT4"),"- 65.1 68.5 - -"),
    (dict(method="RTN",format="INT",protocol="β=5"),"3.5 28.5 76.9 83.2 84.9"),
    (dict(method="RTN",format="INT",protocol="β=7"),"39.0 69.9 82.1 84.7 86.5"),
    (dict(method="RTN",format="INT",protocol="β=15"),"71.1 79.8 84.5 85.6 87.5"),
],benchmark="ImageNet",metric="Classification accuracy",direction="higher",notes="All GEMMs. ∗ PTQ4ViT uses twin uniform quantization.")
table(4,"Table 4",[dict(method=x) for x in ["FP32","BF16","β = 255","β = 31","β = 15"]],[
    (dict(model="RoBERTa-Small"),"1.869 1.868 1.823 1.840 1.891"),
    (dict(model="RoBERTa-Base"),"1.611 - - 1.601 -"),
],benchmark="English Wikipedia",metric="Log perplexity",split="validation",direction="lower")
table(4,"Table 5",[dict(method=x) for x in ["FP32","FP16","β = 63†","β = 31†","β = 31∗"]],[
    (dict(model="ViT-Small"),"78.91 79.16 78.94 79.33 79.17"),
],benchmark="ImageNet",metric="Top-1 accuracy",split="validation",direction="higher")
coverage("Tables 1–5 for inference and training. β labels retained without inferring bit widths. Omits unpack ratios and diagnostic experiments.")
