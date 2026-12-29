cols=[dict(metric=m,model=t,unit="G" if m=="BitOPs" else "%",direction="lower" if m=="BitOPs" else "higher")
    for t in ["PreActResNet18","WideResNet32"] for m in ["Natural accuracy","PGD-20 accuracy","PGD-100 accuracy","PGD-20 10-restart accuracy","BitOPs"]]
for i,g in enumerate([[('FGSM', '67.04 41.48 41.37 41.55 569.9 66.76 40.78 40.55 40.74 6824.6'),
  ('FGSM + RPI', '71.44 47.46 46.43 44.50 21.2 68.65 46.25 45.33 43.35 253.3'),
  ('FGSM + RPI + RPT', '80.58 64.08 63.56 60.28 63.5 64.09 50.70 48.72 48.68 759.8'),
  ('FGSM-RS', '86.08 41.76 41.13 41.67 569.9 89.95 45.33 44.77 45.12 6824.6'),
  ('FGSM-RS + RPI', '82.79 52.98 52.07 49.87 21.2 89.17 51.49 49.80 47.17 253.3'),
  ('FGSM-RS + RPI + RPT', '82.11 59.33 59.32 55.52 63.5 87.87 60.07 58.12 56.98 759.8'),
  ('PGD-7', '82.02 51.17 50.93 51.30 569.9 85.25 54.61 54.36 54.68 6824.6'),
  ('PGD-7 + RPI', '80.17 57.09 56.06 53.83 21.2 84.39 59.83 58.17 56.21 253.3'),
  ('PGD-7 + RPI + RPT', '82.16 65.15 64.88 61.82 63.5 81.52 66.75 66.28 64.17 759.8')],
 [('FGSM-RS', '57.60 26.14 25.88 26.36 569.9 67.29 25.35 24.78 25.25 6824.7'),
  ('FGSM-RS + RPI', '57.91 31.71 30.83 28.57 21.2 66.48 32.31 30.58 28.33 253.3'),
  ('FGSM-RS + RPI + RPT', '51.09 36.75 37.18 34.19 63.5 64.95 39.18 38.36 36.44 759.8'),
  ('PGD-7', '56.31 27.97 27.77 28.09 569.9 60.36 31.06 30.86 31.24 6824.7'),
  ('PGD-7 + RPI', '56.68 33.36 32.04 29.90 21.2 59.78 35.57 34.97 32.83 253.3'),
  ('PGD-7 + RPI + RPT', '56.20 41.74 42.10 39.19 63.5 58.41 40.45 40.50 39.51 759.8')]],1):
    table(7,"Table "+str(i),cols,[(dict(method=m),v) for m,v in g],benchmark="CIFAR-10" if i==1 else "CIFAR-100",
        notes="Robust accuracy distinguished from natural accuracy. Bitwidths vary by scheme and are not stated in the table.")
coverage("Tables 1–2. Enhanced DWQ, MobileNet comparisons, other ablations and prose pending.")
