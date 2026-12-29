# Q284  Efficient Exact Verification of Binarized Neural Networks

table(7, "Table 1", [
    {"metric":"Total sparsity"},
    {"metric":"Mean solve time (sub40)","direction":"lower"},
    {"metric":"Max solve time (sub40)","direction":"lower"},
    {"metric":"Natural test accuracy","direction":"higher"},
], [
    ({"method":"Ternary","benchmark":"MNIST","protocol":"ϵ = 0.1"}, "81% 756.288 3600.001 97.59%"),
    ({"method":"BinMask","benchmark":"MNIST","protocol":"ϵ = 0.1"}, "84% 0.002 0.007 97.35%"),
    ({"method":"Ternary","benchmark":"CIFAR10","protocol":"ϵ = 2/255"}, "82% 0.267 5.707 54.78%"),
    ({"method":"BinMask","benchmark":"CIFAR10","protocol":"ϵ = 2/255"}, "79% 0.003 0.005 55.22%"),
],
    evaluator="MiniSatCS for solve times",
    notes="Solve times use 40 randomly chosen test images and a one-hour limit.",
    model="Undefended conv-small")

table(7, "Table 2", [
    {"metric":"Mean solve time (sub40)","direction":"lower"},
    {"metric":"Max solve time (sub40)","direction":"lower"},
    {"metric":"Verifiable accuracy","direction":"higher"},
    {"metric":"Natural test accuracy","direction":"higher"},
], [
    ({"method":"CBD penalty η = 0","benchmark":"MNIST","protocol":"ϵ = 0.3"}, "2442.698 3600.006 - 98.88%"),
    ({"method":"CBD penalty η = 1e−5","benchmark":"MNIST","protocol":"ϵ = 0.3"}, "32.776 1287.739 - 97.37%"),
    ({"method":"CBD penalty η = 1e−4","benchmark":"MNIST","protocol":"ϵ = 0.3"}, "0.009 0.040 69.04% 96.97%"),
    ({"method":"CBD penalty η = 5e−4","benchmark":"MNIST","protocol":"ϵ = 0.3"}, "0.005 0.012 72.48% 96.26%"),
    ({"method":"CBD penalty η = 0","benchmark":"CIFAR10","protocol":"ϵ = 8/255"}, "206.037 3600.001 - 53.91%"),
    ({"method":"CBD penalty η = 1e−5","benchmark":"CIFAR10","protocol":"ϵ = 8/255"}, "0.010 0.019 19.28% 40.80%"),
    ({"method":"CBD penalty η = 1e−4","benchmark":"CIFAR10","protocol":"ϵ = 8/255"}, "0.009 0.013 18.81% 38.75%"),
    ({"method":"CBD penalty η = 5e−4","benchmark":"CIFAR10","protocol":"ϵ = 8/255"}, "0.009 0.014 20.08% 35.17%"),
],
    evaluator="MiniSatCS for solve times",
    notes="Solve times use 40 randomly chosen test images and a one-hour limit.",
    model="Adversarially trained conv-large")

coverage("Tables 1 and 2 cover overall sparsity, solve times and the reported accuracy measures. Per-layer sparsity, cardinality bounds and Tables 3–5 remain untranscribed.")
