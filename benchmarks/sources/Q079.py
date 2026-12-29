values=[('FP32', '32', '32', '81.38 84.53 72.13 79.83 81.80 83.23 85.27'),
 ('FQ-ViT', '4', '4', '0.1 0.1 0.1 0.1 0.1 0.1 0.1'),
 ('PTQ4ViT', '4', '4', '42.57 30.69 36.96 34.08 64.39 76.09 74.02'),
 ('APQ-ViT', '4', '4', '47.95 41.41 47.94 43.55 67.48 77.15 76.48'),
 ('RepQ-ViT', '4', '4', '65.05 68.48 57.43 69.03 75.61 79.45 78.32'),
 ('Ours', '4', '4', '72.88 76.59 66.31 76.00 78.83 81.02 82.46'),
 ('FQ-ViT', '6', '6', '4.26 0.1 58.66 45.51 64.63 66.50 52.09'),
 ('PSAQ-ViT', '6', '6', '37.19 41.52 57.58 63.61 67.95 72.86 76.44'),
 ('Ranking', '6', '6', '− 75.26 − 74.58 77.02 − −'),
 ('PTQ4ViT', '6', '6', '78.63 81.65 69.68 76.28 80.25 82.38 84.01'),
 ('NoisyQuant', '6', '6', '78.65 82.32 − 77.43 80.70 82.86 84.68'),
 ('APQ-ViT', '6', '6', '79.10 82.21 70.49 77.76 80.42 82.67 84.18'),
 ('RepQ-ViT', '6', '6', '80.43 83.62 70.76 78.90 81.27 82.79 84.57'),
 ('Ours', '6', '6', '80.60 83.81 71.52 79.50 81.72 82.76 84.91')]
def config(m,w,a):
    d=dict(method=m.rstrip("*"),weight_bits=w,activation_bits=a,format="FP32" if m=="FP32" else None)
    if m=="Ours":d.update(method="Outlier-aware slicing",calibration="16 batches of 64 samples",hardware="NVIDIA Tesla V100")
    return d
table(6,"Table 1",[dict(model=m) for m in "ViT-S ViT-B DeiT-T DeiT-S DeiT-B Swin-S Swin-B".split()],
    [(config(m,w,a),s) for m,w,a,s in values],benchmark="ImageNet",metric="top-1 accuracy",direction="higher",unit="%")
coverage("Table 1 only, with all model columns. Calibration uses 16 batches of 64 samples. Other panels and inline scores remain to check.")
