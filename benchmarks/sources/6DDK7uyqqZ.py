# 6DDK7uyqqZ  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"model":"Cosmos-Policy","benchmark":"LIBERO Spatial"},
    {"model":"Cosmos-Policy","benchmark":"LIBERO Object"},
    {"model":"Cosmos-Policy","benchmark":"LIBERO Goal"},
    {"model":"Cosmos-Policy","benchmark":"LIBERO Long"},
    {"model":"Cosmos-Policy","benchmark":"LIBERO Avg."},
    {"model":"FastWAMJoint","benchmark":"LIBERO Spatial"},
    {"model":"FastWAMJoint","benchmark":"LIBERO Object"},
    {"model":"FastWAMJoint","benchmark":"LIBERO Goal"},
    {"model":"FastWAMJoint","benchmark":"LIBERO Long"},
    {"model":"FastWAMJoint","benchmark":"LIBERO Avg."},
    {"model":"Cosmos-Edge","benchmark":"RoboLab"},
], [
    ({"method":"Original","format":"FP"}, "98.3 100.0 97.9 98.0 98.5 99.2 99.4 98.6 98.4 98.9 21.83"),
    ({"method":"SmoothQuant","weight_bits":"4","activation_bits":"8"}, "98.0 99.7 98.4 95.6 97.9 96.8 98.4 97.2 96.2 97.2 13.67"),
    ({"method":"PTQ4DiT","weight_bits":"4","activation_bits":"8"}, "98.8 99.6 96.1 97.7 98.1 97.8 98.6 98.0 96.0 97.6 13.67"),
    ({"method":"Q-DiT","weight_bits":"4","activation_bits":"8"}, "97.5 99.9 96.8 96.7 97.7 97.4 98.4 97.8 96.6 97.6 12.17"),
    ({"method":"SteerQuant","weight_bits":"4","activation_bits":"8"}, "98.3 99.9 98.1 98.0 98.6 97.8 99.4 98.2 96.8 98.1 14.67"),
    ({"method":"QuaRot","weight_bits":"4","activation_bits":"4"}, "98.2 99.2 96.1 98.1 97.9 99.0 99.6 98.2 97.8 98.7 12.25"),
    ({"method":"Atom","weight_bits":"4","activation_bits":"4"}, "96.2 98.7 96.6 97.3 97.2 97.8 97.4 98.8 98.6 98.2 13.50"),
    ({"method":"SVDQuant","weight_bits":"4","activation_bits":"4"}, "98.4 99.7 96.7 97.7 98.1 98.2 98.4 98.6 97.6 98.2 16.00"),
    ({"method":"SteerQuant","weight_bits":"4","activation_bits":"4"}, "98.3 99.7 97.7 97.5 98.3 98.8 99.8 98.4 96.6 98.4 17.33"),
],
    metric="Success rate",
    direction="higher",
    unit="%",
    protocol="Closed-loop")

coverage("Table 1 covers LIBERO and RoboLab. Inference efficiency, ablations and the real-world task panel are omitted.")
