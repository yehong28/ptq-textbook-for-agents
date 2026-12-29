# Q280  Double Quantization for Communication-Efficient Distributed Optimization

table(9, "Table 1", [
    {"metric":"Transmitted bits","direction":"lower","unit":"bits"},
    {"metric":"Ratio","direction":"higher"},
], [
    ({"method":"AsyFPG"}, "2.42e9 −"),
    ({"method":"Acc-AsyFPG"}, "6.87e8 3.52×"),
    ({"method":"QSVRG"}, "4.50e8 5.38×"),
    ({"method":"HALP"}, "7.36e8 3.29×"),
    ({"method":"AsyLPG"}, "3.33e8 7.28×"),
    ({"method":"Sparse-AsyLPG"}, "2.73e8 8.87×"),
    ({"method":"Acc-AsyLPG"}, "1.26e8 19.13×"),
],
    model="3-layer fully connected neural network",
    benchmark="MNIST",
    protocol="Training loss first below 0.05")

table(9, "Table 1", [
    {"metric":"Transmitted bits","direction":"lower","unit":"bits"},
], [
    ({"format":"µ=0.005, bx=11"}, "2.42e7"),
    ({"format":"µ=2.0, bx=6"}, "1.24e7"),
    ({"format":"µ=0.01, bx=10"}, "2.33e7"),
    ({"format":"µ=10, bx=5"}, "1.14e7"),
    ({"format":"µ=0.05, bx=9"}, "1.52e7"),
    ({"format":"µ=50, bx=4"}, "1.08e7"),
    ({"format":"µ=0.1, bx=8"}, "1.07e7"),
    ({"format":"µ=150, bx=3"}, "1.44e7"),
    ({"format":"µ=0.5, bx=7"}, "1.12e7"),
    ({"format":"µ=800, bx=2"}, "2.16e8"),
],
    model="3-layer fully connected neural network",
    benchmark="MNIST",
    method="AsyLPG",
    protocol="µ sweep")

coverage("Both halves of Table 1 are included. The left reports communication until a loss threshold, the right varies µ for AsyLPG. Training curves are excluded.")
