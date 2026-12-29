# IntLoRA: Integral Low-rank Adaptation of Quantized Diffusion Models
table(5,"Table 1",[dict(metric=m,direction=d) for m,d in [("DINO","higher"),("CLIP-I","higher"),("CLIP-T","higher"),("LPIPS","lower")]],[
    (dict(method="LoRA",weight_bits="16",activation_bits="16"), "0.4828 0.6968 0.2954 0.8076"),
    (dict(method="QLoRA",weight_bits="8",activation_bits="8"), "0.4153 0.6661 0.2824 0.8088"),
    (dict(method="QA-LoRA",weight_bits="8",activation_bits="8"), "0.4156 0.6664 0.2834 0.8086"),
    (dict(method="IR-QLoRA",weight_bits="8",activation_bits="8"), "0.4070 0.6630 0.2841 0.8110"),
    (dict(method="IntLoRASHIFT",weight_bits="8",activation_bits="8"), "0.4353 0.6842 0.2841 0.8257"),
    (dict(method="IntLoRAMUL",weight_bits="8",activation_bits="8"), "0.4498 0.6882 0.2858 0.8062"),
    (dict(method="QLoRA",weight_bits="4",activation_bits="8"), "0.2136 0.6134 0.2510 0.8201"),
    (dict(method="QA-LoRA",weight_bits="4",activation_bits="8"), "0.4127 0.6897 0.2700 0.8281"),
    (dict(method="IR-QLoRA",weight_bits="4",activation_bits="8"), "0.3722 0.6719 0.2707 0.8186"),
    (dict(method="IntLoRASHIFT",weight_bits="4",activation_bits="8"), "0.4039 0.6716 0.2709 0.8187"),
    (dict(method="IntLoRAMUL",weight_bits="4",activation_bits="8"), "0.4242 0.6913 0.2710 0.8181"),
],model="StableDiffusionV1.5",benchmark="Dreambooth")
table(6,"Table 2",[dict(benchmark=b,protocol=f"{n}-bit panel") for n in [8,4] for b in ["S2I","L2F","C2I"]],[
    (dict(method="LoRA(FP16)"), "31.39 37.50 16.05 31.39 37.50 16.05"),
    (dict(method="QLoRA"), "31.09 38.88 15.34 71.75 117.37 62.49"),
    (dict(method="QALoRA"), "31.32 38.88 15.34 31.51 43.09 16.73"),
    (dict(method="IR-QLoRA"), "31.81 36.30 15.70 35.83 39.63 18.30"),
    (dict(method="IntLoRASHIFT"), "31.38 34.46 15.76 32.85 35.06 17.65"),
    (dict(method="IntLoRAMUL"), "31.08 37.52 15.26 30.87 33.62 16.32"),
],model="StableDiffusionV1.5",metric="FID",direction="lower",notes="LoRA FP16 appears in both panels.")
table(7,"Table 3",[dict(metric="Training time",direction="lower",unit="s/img"),dict(metric="Model size",direction="lower",unit="MB"),
    dict(metric="CLIP-I",direction="higher"),dict(metric="CLIP-T",direction="higher")],[
    (dict(method="LoRA",format="W32A32"), "0.68 7700 0.6968 0.2954"),
    (dict(method="QLoRA",format="W8A8"), "0.85 1925 0.6661 0.2824"),
    (dict(method="IntLoRASHIFT",format="W8A8"), "0.84 1925 0.6842 0.2841"),
    (dict(method="IntLoRAMUL",format="W8A8"), "0.87 1925 0.6882 0.2858"),
    (dict(method="QLoRA",format="W4A8"), "0.85 963.1 0.6134 0.2510"),
    (dict(method="IntLoRASHIFT",format="W4A8"), "0.84 963.1 0.6716 0.2709"),
    (dict(method="IntLoRAMUL",format="W4A8"), "0.87 963.1 0.6913 0.2710"),
],model="StableDiffusionV1.5",benchmark="Dreambooth",hardware="RTX 3090 (training time)")
table(8,"Table 5",[dict(method=m,format=f) for m,f in [("LoRA","W16A16"),("QLoRA","W8A8"),("QA-LoRA","W8A8"),("OursSHIFT","W8A8"),("OursMUL","W8A8")]],[
    (dict(model="Llama3-8B"),"64.24 64.06 63.53 64.10 64.23"),
],metric="Accuracy",benchmark="GSM8K",training="MetaMathQA",direction="higher",unit="%")
table(8,"Table 6",[dict(metric=m,direction=d) for m,d in [("IS","higher"),("FID","lower"),("sFID","lower"),("Precision","higher")]],[
    (dict(method="EfficientDM"), "178.20 13.42 26.67 0.70"),
    (dict(method="OursSHIFT"), "116.50 20.20 26.79 0.63"),
    (dict(method="OursMUL"), "199.20 10.43 24.02 0.79"),
],model="LDM-4",benchmark="ImageNet 256×256",weight_bits="4",activation_bits="4",training="500 epochs, DDIM step=20")
coverage("Tables 1–3, 5 and 6. Omits distribution shape ablation and binary PTQ flags.")
