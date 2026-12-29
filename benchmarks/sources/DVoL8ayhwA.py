# DVoL8ayhwA  Under review as a conference paper at ICLR 2027

table(7, "Table 2", [
    {"metric":"Win vs. Fixed ⋆","direction":"higher","unit":"%"},
    {"metric":"Mean relative MSE reduction vs. Fixed ⋆","direction":"higher","unit":"%"},
    {"metric":"Mean relative MSE reduction vs. uniform-CVT","direction":"higher","unit":"%"},
], [
    ({"model":"ResNet-50","method":"uniform-CVT"}, "36.7 −0.36 —"),
    ({"model":"ResNet-50","method":"OAPC(hard)"}, "40.2±3.02 −0.39±0.14 −0.03±0.14"),
    ({"model":"ResNet-50","method":"weighted k-means"}, "44.7±0.88 −0.21±0.03 +0.15±0.03"),
    ({"model":"ConvNeXt-T","method":"uniform-CVT"}, "66.3 +3.17 —"),
    ({"model":"ConvNeXt-T","method":"OAPC(hard)"}, "58.8±2.04 +1.80±0.24 −1.68±0.22"),
    ({"model":"ConvNeXt-T","method":"weighted k-means"}, "59.0±1.53 +1.42±0.25 −2.03±0.28"),
    ({"model":"ViT-B/16","method":"uniform-CVT"}, "48.3 +0.04 —"),
    ({"model":"ViT-B/16","method":"OAPC(hard)"}, "45.0±3.84 −0.31±0.45 −0.38±0.45"),
    ({"model":"ViT-B/16","method":"weighted k-means"}, "54.7±1.53 +0.67±0.11 +0.61±0.11"),
],
    benchmark="COCO",
    protocol="Global MSE, N = 32, 300 images",
    notes="Stochastic entries use mean ± sample SD across three seeds.")

coverage("Table 2 global MSE comparisons for all three backbones. Other experiments, plotted values and absolute errors in the appendix are excluded.")
