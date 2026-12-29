# Pages 8–9 inspected visually. The three result tables and the figure use embedded images.
def option(fwd,bwd):
    return dict(method=fwd+" forward, "+bwd+" backward",format=fwd,training="Backward "+bwd,
          weight_bits=fwd.lstrip("INTFP"),activation_bits=fwd.lstrip("INTFP"))
configs=[option("FP32","FP32")]+[option("INT4",s) for s in ("FP32","TPR FP4","dx(FP4) dW(FP8)","TPR FP4 bot 1x1(FP8)","TPR FP4 1x1(FP8)")]
note="Visual transcription from the page image. Training results use custom PyTorch emulation."
for i,benchmark,rows in [
    (1,"CIFAR10",[("VGG16","92.07 91.81 91.47 91.81 - -"),("GoogLeNet","94.68 94.50 94.17 94.12 - -"),
       ("ResNet18","93.01 92.97 92.74 92.76 - -"),("ResNet50","94.70 94.34 93.42 93.77 94.03 94.36"),
       ("ResNet101","95.04 94.76 93.79 94.34 94.19 94.43"),("DenseNet121","95.06 95.08 94.71 94.82 - 94.91"),
       ("MobileNetV2","93.00 92.97 91.80 92.39 - -")]),
    (2,"ImageNet",[("Alexnet","57.56 57.51 56.38 57.11 - -"),("ResNet18","69.40 69.43 68.27 68.99 - -"),
       ("ResNet50","76.48 75.76 74.01 74.92 74.99 75.51"),("MobileNetV2","71.85 69.77 68.85 69.65 - -")])]:
    table(9,"Table "+str(i),configs,[(dict(model=m),s) for m,s in rows],benchmark=benchmark,split="test",metric="accuracy",direction="higher",notes=note)
table(9,"Table 3",[configs[i] for i in (0,2,3)],[
    (dict(model="2-layer-LSTM",benchmark="PTB",split="test",metric="perplexity",direction="lower"),"83.3 85.3 83.8"),
    (dict(model="4-layer-biLSTM",benchmark="SWB300",metric="WER",direction="lower"),"9.9 11.3 10.4"),
    (dict(model="Transformer-base",benchmark="WMT En-De",metric="BLEU",direction="higher"),"27.5 25.4 25.9")],notes=note)
table(8,"Figure 6(c)",[{}],[(option(f,b),v) for f,b,v in [
    ("FP16","FP16","1.0"),("FP8","FP8","2.0"),("INT4","FP16","1.4"),("INT4","FP8","2.7"),("INT4","FP4","7.3"),
    ("INT4","dx(FP4)dw(FP8)","3.9"),("INT4","FP4 all 1x1(FP8)","4.0"),("INT4","FP4 bot1x1(FP8)","5.2")]],
    benchmark="training",model=None,metric="estimated performance vs FP16",direction="higher",unit="×",
    notes="Visual transcription. The figure reports estimates and does not identify a specific model in panel (c).")
coverage("Tables 1–3 manually transcribed from the composite image on p. 9. Figure 6(c) on p. 8 reports estimated speed ratios. The remaining plots were not digitized.")
