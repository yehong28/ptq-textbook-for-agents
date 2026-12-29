def settings(name):
    return dict(method=name,format="Symmetric uniform weights and gradients, asymmetric uniform activations",
                mixed_precision="INT4, INT6, INT8",training="Thr 3, update frequency 0.05, ratios 10/20/30") if name=="AMPA" else dict(method=name)
for i,g in zip([5,6,7,9,10],[[('ResNet-20', 'UI8', '92.32 91.95 7.70 0'),
  ('ResNet-20', 'DAI8', '92.35 92.76'),
  ('ResNet-20', 'AMPA', '92.63 92.26 4.50 41.59'),
  ('MobileNetV2', 'UI8', '94.39 93.38 16.20 0'),
  ('MobileNetV2', 'DAI8', '94.73 94.37'),
  ('MobileNetV2', 'AMPA', '95.01 94.62 8.78 45.79'),
  ('InceptionV3', 'UI8', '94.89 95.00 650.1 0'),
  ('InceptionV3', 'DAI8', '95.00 95.21'),
  ('InceptionV3', 'AMPA', '95.58 94.56 370.2 43.06'),
  ('ResNet-32', 'UI8', '- 93.75 13.14 0'),
  ('ResNet-32', 'AMPA', '93.74 93.39 8.08 38.49'),
  ('ResNet-56', 'UI8', '- 94.04 24.00 0'),
  ('ResNet-56', 'AMPA', '94.23 93.63 14.21 40.81'),
  ('ViT', 'UI8', '- 83.23 117.8 0'),
  ('ViT', 'AMPA', '83.68 82.34 76.13 35.37')],
 [('ResNet-18', 'UI8', '- 75.49 106.3 0'),
  ('ResNet-18', 'AMPA', '75.83 74.53 59.08 44.42'),
  ('MobileNetV2', 'UI8', '- 70.91 12.00 -'),
  ('MobileNetV2', 'AMPA', '70.57 70.32 6.64 44.66'),
  ('InceptionV3', 'UI8', '- 78.46 650.1 -'),
  ('InceptionV3', 'AMPA', '79.01 78.71 371.5 42.85')],
 [('ResNet-18', 'WAGEUBN', '68.70 67.40 325.1 0'),
  ('ResNet-18', 'UI8', '70.30 69.67'),
  ('ResNet-18', 'DAI8', '70.22 70.21'),
  ('ResNet-18', 'AMPA', '70.52 69.58 171.0 47.40'),
  ('ResNet-34', 'WAGEUBN', '71.99 68.50 681.5 0'),
  ('ResNet-34', 'UI8', '73.68 73.29'),
  ('ResNet-34', 'DAI8', '73.46 73.40'),
  ('ResNet-34', 'AMPA', '73.57 72.55 375.9 44.84'),
  ('ResNet-50', 'WAGEUBN', '74.66 69.07 761.9 0'),
  ('ResNet-50', 'UI8', '76.60 76.34'),
  ('ResNet-50', 'DAI8', '76.50 76.59'),
  ('ResNet-50', 'AMPA', '76.60 74.94 451.7 40.71'),
  ('MobileNetV2', 'WAGEUBN', '71.99 68.50 51.44 0'),
  ('MobileNetV2', 'UI8', '72.39 71.20'),
  ('MobileNetV2', 'DAI8', '72.44 71.92'),
  ('MobileNetV2', 'AMPA', '72.19 69.62 29.83 42.01'),
  ('ViT-S', 'UI8', '- 76.92 803.7 0'),
  ('ViT-S', 'AMPA', '79.90 75.54 489.6 39.08')],
 [('Dsb2018', 'UI8', '- 91.41 1240.5 -'),
  ('Dsb2018', 'AMPA', '91.72 91.24 734.1 40.82'),
  ('Kvasir', 'UI8', '- 83.58 2203.2 -'),
  ('Kvasir', 'AMPA', '83.60 82.97 1125.2 48.93')],
 [('Wikitext-2', 'UI8', '- 120.36 349.2 0'),
  ('Wikitext-2', 'AMPA', '119.20 121.34 198.6 43.14'),
  ('Wikitext-103', 'UI8', '- 25.56 2950.57 0'),
  ('Wikitext-103', 'AMPA', '25.00 27.68 1575.90 46.59'),
  ('Penn Treebank', 'UI8', '- 97.25 698.5 0'),
  ('Penn Treebank', 'AMPA', '96.67 97.33 422.6 39.50')]]):
    metric="perplexity" if i==10 else "Dice" if i==9 else "top-1 accuracy"
    common=dict(metric=metric,direction="lower" if i==10 else "higher",unit=None if i==10 else "%")
    cols=[dict(common,protocol="FP32 reference"),dict(common,protocol="Quantized"),dict(metric="BOPS",direction="lower",unit="G"),
        dict(metric="BitOPs reduction ratio",unit="%",direction="higher")]
    rows=[]
    for m,t,v in g:
        d=settings(t)
        if i==10:
            depth={"Wikitext-2":"6","Wikitext-103":"16","Penn Treebank":"12"}[m]
            d.update(model="Transformer "+depth+" layers",benchmark=m,notes="100 epochs")
        elif i==9:
            d.update(model="U-Net",benchmark=m,notes="100 epochs, image size "+("96" if m=="Dsb2018" else "128"))
        else:d.update(model=m,benchmark={5:"CIFAR-10",6:"CIFAR-100",7:"ImageNet"}[i])
        table(7 if i<=7 else 8,"Table "+str(i),cols[:len(v.split())],[(d,v)])
coverage("Tables 5–7 and 9–10, classification, segmentation and language modeling. Merged BOPS labels retained only where printed. Earlier diagnostics and ablations pending.")
