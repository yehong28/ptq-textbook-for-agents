models=[('ResNet-18',
  '69.76 89.08',
  ['69.63 88.96 69.67 89.02 69.06 88.72 66.81 87.39 55.53 79.21 0.85 2.68',
   '69.79 89.15 69.84 89.15 69.83 89.12 69.70 88.93 69.11 88.69 66.76 87.45']),
 ('ResNet-50',
  '76.15 92.87',
  ['76.12 92.88 76.07 92.86 75.87 92.82 75.17 92.50 70.14 89.57 4.22 11.53',
   '76.20 92.97 76.16 92.91 76.17 92.90 76.05 92.82 75.58 92.57 73.64 91.61']),
 ('ResNet-101',
  '77.47 93.56',
  ['77.32 93.57 77.28 93.51 77.06 93.47 76.25 93.05 72.67 90.87 9.19 20.05',
   '77.55 93.59 77.44 93.59 77.51 93.60 77.55 93.59 76.89 93.31 74.98 92.42']),
 ('VGG-16-BN',
  '73.37 91.50',
  ['73.36 91.51 73.34 91.48 73.12 91.36 72.37 90.86 66.36 87.26 1.16 4.49',
   '73.43 91.61 73.37 91.52 73.22 91.53 73.37 91.50 72.97 91.35 72.11 90.77'])]
metrics=["top-1 accuracy","top-5 accuracy"]
shared=dict(benchmark="ImageNet",direction="higher",unit="%")
table(7,"Table 1",[dict(metric=k) for k in metrics],[(dict(model=m,method="Original"),v) for m,v,g in models],**shared)
table(7,"Table 1",[dict(weight_bits=b,metric=k) for b in "876543" for k in metrics],
    [(dict(model=m,method=t,notes="Unquantized activations"),v) for m,f,g in models for t,v in zip(["TF-Lite","Bit-split"],g)]+[
    (dict(method="Bit-split (A8)",activation_bits="8",model="ResNet-18",format="Per-layer activations"),"69.82 89.15 69.82 89.05 69.80 89.12 69.64 88.98 69.10 88.69 66.75 87.46")],**shared)
table(7,"Table 2",[dict(activation_bits=b) for b in "876543"],[
    (dict(method="Bit-split + per-layer"),"69.82 69.78 69.79 69.37 68.31 64.77"),
    (dict(method="Bit-split + per-channel"),"69.79 69.86 69.79 69.63 68.83 65.91"),
    (dict(method="Bit-split + ECAQ"),"69.74 69.75 69.70 69.52 68.76 66.21")],model="ResNet-18",weight_bits="8",metric="top-1 accuracy",**shared)
coverage("Tables 1–2. Object detection, remaining comparisons and prose pending.")
