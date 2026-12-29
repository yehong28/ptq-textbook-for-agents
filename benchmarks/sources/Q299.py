# Q299  Asynchronous Decentralized SGD with Quantized and Local Updates

table(10, "Table 1", [
    {"metric":"Top-1 accuracy","direction":"higher"},
], [
    ({"model":"ResNet20","benchmark":"CIFAR-10","method":"SGD","training":"200 epochs"}, "91.7%"),
    ({"model":"ResNet20","benchmark":"CIFAR-10","method":"LB SGD","training":"200 epochs"}, "91.57%"),
    ({"model":"ResNet20","benchmark":"CIFAR-10","method":"SwarmSGD","training":"300 epochs, 4 local steps"}, "91.59%"),
    ({"model":"ResNet18","benchmark":"ImageNet","method":"SGD","training":"90 epochs"}, "69.76%"),
    ({"model":"ResNet18","benchmark":"ImageNet","method":"LB SGD","training":"90 epochs"}, "69.17%"),
    ({"model":"ResNet18","benchmark":"ImageNet","method":"SwarmSGD","training":"240 epochs, 3 local steps"}, "69.79%"),
    ({"model":"ResNet50","benchmark":"ImageNet","method":"SGD","training":"90 epochs"}, "76.14%"),
    ({"model":"ResNet50","benchmark":"ImageNet","method":"LB SGD","training":"90 epochs"}, "76.01%"),
    ({"model":"ResNet50","benchmark":"ImageNet","method":"SwarmSGD","training":"240 epochs, 2 local steps"}, "76.08%"),
],
    split="Validation",
    protocol="32 nodes")

coverage("Table 1 covers training schedules and accuracy recovery. The table does not label an 8-bit setting, so the separate quantization claim in prose was not attached to these cells. Translation results are plotted or given in prose.")
