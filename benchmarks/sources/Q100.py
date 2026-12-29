methods=[dict(method="FP32",format="FP32",weight_bits="32",activation_bits="32"),
    dict(method="UI4",format="INT4",weight_bits="4",activation_bits="4"),dict(method="UI8",format="INT8",weight_bits="8",activation_bits="8"),
    dict(method="LBI-FL",mixed_precision="INT4, INT6 and INT8, weights, activations and gradients",training="Dynamic allocation every 5 epochs starting at epoch 10")]
for i,groups in enumerate([[['83.36 45.5 -', '81.97 0.71 75', '82.91 2.84 0', '81.79 1.38 51.49'],
  ['84.21 114.2 -', '82.71 1.78 75', '84.23 7.14 0', '84.16 3.28 54.06'],
  ['85.19 258.4 -', '77.90 4.04 75', '84.93 16.15 0', '83.52 8.45 47.68'],
  ['73.85 1910.5 -', '69.33 29.9 75', '71.85 119.4 0', '72.55 60.3 49.51'],
  ['92.04 290.6 -', '85.83 4.54 75', '89.65 18.2 0', '89.02 8.83 51.39']],
 [['48.55 45.5 -', '44.83 0.71 75', '46.91 2.85 0', '47.41 1.39 50.98'],
  ['54.35 114.4 -', '49.35 1.79 75', '53.57 7.15 0', '53.48 3.30 53.81'],
  ['51.71 1910.5 -', '46.39 29.9 75', '49.32 119.4 0', '48.32 57.2 52.08'],
  ['74.52 291.0 -', '60.31 4.55 75', '72.37 18.2 0', '71.61 8.84 51.40']]],2):
    models=["LeNet","ResNet-18"]+(["ResNet-50"] if i==2 else [])+["ViT-S","MobileNet-V2"]
    table(7,"Table "+str(i),[dict(metric="top-1 accuracy",direction="higher",unit="%"),dict(metric="BitOPs",direction="lower",unit="G"),dict(metric="RR",direction="higher",unit="%")],
        [(dict(d,model=model),v) for model,g in zip(models,groups) for d,v in zip(methods,g)],benchmark="CIFAR-10" if i==2 else "CIFAR-100")
coverage("Tables 2–3. RR is retained with its original label. Convergence, ablations and other comparisons remain to check.")
