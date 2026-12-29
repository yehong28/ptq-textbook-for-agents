# Q174  Inference from Quantized Data via Normal Variance-Mean Mixtures

table(8, "Table 1", [
    {"metric":"Accuracy","direction":"higher"},
    {"metric":"RMSE","direction":"lower"},
    {"metric":"Time","direction":"lower","unit":"s"},
], [
    ({"method":"SVD"}, "0.4261 0.9148 364.36"),
    ({"method":"L2 regularization"}, "0.4388 0.9355 165.08"),
    ({"method":"Nuclear norm"}, "0.3802 1.1662 867.39"),
    ({"method":"Gaussian"}, "0.4363 0.9486 25.26"),
    ({"method":"1-bit Gaussian"}, "0.4217 0.9659 110.44"),
    ({"method":"Multi-bit Gaussian"}, "0.4453 0.9151 90.84"),
    ({"method":"Multi-bit t (prop.)"}, "0.4464 0.9091 232.16"),
    ({"method":"Multi-bit GH (prop.)"}, "0.4503 0.8908 272.18"),
],
    benchmark="MovieLens 1M",
    model="Matrix completion")

table(9, "Table 2", [
    {"protocol":"SNR = 0 dB","metric":"Cos Sim","direction":"higher"},
    {"protocol":"SNR = 0 dB","metric":"Time","direction":"lower","unit":"s"},
    {"protocol":"SNR = -5 dB","metric":"Cos Sim","direction":"higher"},
    {"protocol":"SNR = -5 dB","metric":"Time","direction":"lower","unit":"s"},
    {"protocol":"SNR = -10 dB","metric":"Cos Sim","direction":"higher"},
    {"protocol":"SNR = -10 dB","metric":"Time","direction":"lower","unit":"s"},
], [
    ({"method":"RSS"}, "0.7872 0.2639 0.6598 0.2651 0.3027 0.2546"),
    ({"method":"AOP"}, "0.7052 0.2689 0.4041 0.2951 0.2209 0.2738"),
    ({"method":"1-bit Gaussian"}, "0.8220 2.7704 0.5487 3.0875 0.2896 2.7202"),
    ({"method":"1-bit t (prop.)"}, "0.8396 2.8573 0.5678 3.1643 0.3031 3.3174"),
    ({"method":"1-bit GH (prop.)"}, "0.8906 2.7252 0.7705 3.2215 0.5386 3.5325"),
],
    benchmark="1-bit compressive sensing",
    model="Quantized compressed sensing")

coverage("Tables 1 and 2 include accuracy, error, similarity and runtime. Curve-only results and supplementary experiments are not transcribed.")
