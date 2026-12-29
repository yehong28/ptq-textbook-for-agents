# 1603.05279  XNOR-Net: ImageNet Classiﬁcation Using Binary

table(12, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"BWN"}, "56.8 79.4"),
    ({"method":"BC[11]"}, "35.4 61.0"),
    ({"method":"XNOR-Net"}, "44.2 69.2"),
    ({"method":"BNN[11]"}, "27.9 50.42"),
    ({"method":"AlexNet[1]"}, "56.6 80.2"),
],
    model="AlexNet",
    benchmark="ImageNet")

table(13, "Table 2", [
    {"model":"ResNet-18","metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"model":"ResNet-18","metric":"Top-5 accuracy","direction":"higher","unit":"%"},
    {"model":"GoogLenet","metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"model":"GoogLenet","metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"Binary-Weight-Network"}, "60.8 83.0 65.5 86.1"),
    ({"method":"XNOR-Network"}, "51.2 73.2 N/A N/A"),
    ({"method":"Full-Precision-Network"}, "69.3 89.2 71.3 90.0"),
],
    benchmark="ImageNet")

coverage("Tables 1 and 2 include all classification comparisons on AlexNet, ResNet-18 and GoogLenet. Component ablations and training curves are omitted.")
