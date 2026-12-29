# Q272  Communication-Efficient Distributed Learning via Lazily Aggregated Quantized Gradients

table(8, "Table 2", [
    {"metric":"Iterations"},
    {"metric":"Communications"},
    {"metric":"Accuracy","direction":"higher"},
], [
    ({"method":"LAQ","model":"logistic"}, "2673 620 0.9082"),
    ({"method":"LAQ","model":"neural network"}, "8000 31845 0.9433"),
    ({"method":"GD","model":"logistic"}, "2820 28200 0.9082"),
    ({"method":"GD","model":"neural network"}, "8000 80000 0.9433"),
    ({"method":"QGD","model":"logistic"}, "2805 28050 0.9082"),
    ({"method":"QGD","model":"neural network"}, "8000 80000 0.9433"),
    ({"method":"LAG","model":"logistic"}, "2659 2382 0.9082"),
    ({"method":"LAG","model":"neural network"}, "8000 29916 0.9433"),
],
    benchmark="MNIST",
    protocol="Gradient methods, residual 10−6 for logistic regression, fixed iterations for neural network")

table(9, "Table 3", [
    {"metric":"Iterations"},
    {"metric":"Communications"},
    {"metric":"Accuracy","direction":"higher"},
], [
    ({"method":"SLAQ","model":"logistic"}, "1000 8255 0.9018"),
    ({"method":"SLAQ","model":"neural network"}, "1500 11192 0.9107"),
    ({"method":"SGD","model":"logistic"}, "1000 10000 0.9021"),
    ({"method":"SGD","model":"neural network"}, "1500 15000 0.9100"),
    ({"method":"QSGD","model":"logistic"}, "1000 10000 0.9021"),
    ({"method":"QSGD","model":"neural network"}, "1500 15000 0.9100"),
    ({"method":"SSGD","model":"logistic"}, "1000 10000 0.9013"),
    ({"method":"SSGD","model":"neural network"}, "1500 15000 0.9104"),
],
    benchmark="MNIST",
    protocol="Stochastic gradient methods, mini-batch 500")

coverage("Tables 2 and 3 include accuracy, iterations and communication counts. The transmitted bit counts have flattened scientific exponents in the text and are omitted. Plots were not digitized.")
