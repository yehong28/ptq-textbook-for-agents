# 1903.05662  Published as a conference paper at ICLR 2019

table(9, "Table 1", [
    {"method":"identity"},
    {"method":"vanilla ReLU"},
    {"method":"clipped ReLU"},
], [
    ({"model":"LeNet5","benchmark":"MNIST","activation_bits":"2"}, "98.49 99.24 99.23"),
    ({"model":"LeNet5","benchmark":"MNIST","activation_bits":"4"}, "98.98 99.32 99.24"),
    ({"model":"VGG11","benchmark":"CIFAR-10","activation_bits":"2"}, "86.58 88.69 90.92"),
    ({"model":"VGG11","benchmark":"CIFAR-10","activation_bits":"4"}, "90.19 92.01 92.08"),
    ({"model":"ResNet20","benchmark":"CIFAR-10","activation_bits":"2"}, "46.52 48.05 88.39"),
    ({"model":"ResNet20","benchmark":"CIFAR-10","activation_bits":"4"}, "54.16 86.59 91.24"),
],
    metric="Validation accuracy",
    direction="higher",
    unit="%",
    protocol="Float weights, quantized activations")

coverage("Table 1 includes the validation accuracy after the slash for each estimator and bit setting. Training loss and instability figures are omitted.")
