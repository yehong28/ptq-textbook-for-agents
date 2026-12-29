# Q275  Latent Weights Do Not Exist: Rethinking Binarized Neural Network Optimization

table(7, "Table 1", [
    {"method":"Bop","metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"method":"Bop","metric":"Top-5 accuracy","direction":"higher","unit":"%"},
    {"method":"Latent weights","metric":"Top-1 accuracy","direction":"higher","unit":"%"},
    {"method":"Latent weights","metric":"Top-5 accuracy","direction":"higher","unit":"%"},
], [
    ({"model":"BinaryNet"}, "41.1 65.4 40.1 66.3"),
    ({"model":"XNOR-Net"}, "45.9 70.0 44.2 69.2"),
    ({"model":"BiReal-Net"}, "56.6 79.4 56.4 79.5"),
],
    benchmark="ImageNet")

coverage("Table 1 includes all three ImageNet models and both training schemes. Learning curves and appendix results are omitted.")
