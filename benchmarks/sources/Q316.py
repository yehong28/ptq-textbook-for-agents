# Q316  Fine-tuning Language Models over Slow Networks using Activation Quantization with Guarantees

table(9, "Table 2", [
    {"method":"FP32","format":"FP32"},
    {"method":"DirectQ","format":"fw3 bw6","activation_bits":"3"},
    {"method":"DirectQ","activation_bits":"4","format":"fw4 bw8"},
    {"method":"AQ-SGD","format":"fw3 bw6","activation_bits":"3"},
    {"method":"AQ-SGD","activation_bits":"4","format":"fw4 bw8"},
], [
    ({"protocol":"10 Gbps"}, "3.8 4.0 4.1 4.0 4.0"),
    ({"protocol":"1 Gbps"}, "3.2 4.0 4.0 4.0 3.9"),
    ({"protocol":"500 Mbps"}, "2.7 3.9 3.9 3.9 3.9"),
    ({"protocol":"300 Mbps"}, "1.8 3.9 3.8 3.8 3.8"),
    ({"protocol":"100 Mbps"}, "0.5 3.5 3.0 3.4 3.0"),
],
    model="GPT2-1.5B",
    benchmark="Distributed fine-tuning",
    hardware="AWS p3.2xlarge, V100",
    notes="Table does not specify which language modeling corpus. fw and bw describe forward activations and backward gradients.",
    metric="Training throughput",
    direction="higher")

table(9, "Table 3", [
    {"metric":"Forward computation time","direction":"lower","unit":"ms"},
    {"metric":"Forward communication time","direction":"lower","unit":"ms"},
    {"metric":"Backward computation time","direction":"lower","unit":"ms"},
    {"metric":"Backward communication time","direction":"lower","unit":"ms"},
], [
    ({"protocol":"500 Mbps, per micro batch"}, "45 13 135 25"),
    ({"protocol":"300 Mbps, per micro batch"}, "45 21 135 42"),
    ({"protocol":"200 Mbps, per micro batch"}, "45 31 135 63"),
    ({"protocol":"100 Mbps, per micro batch"}, "45 63 135 125"),
],
    model="GPT2-1.5B",
    benchmark="Distributed fine-tuning",
    hardware="AWS p3.2xlarge, V100",
    notes="Table does not specify which language modeling corpus. fw and bw describe forward activations and backward gradients.",
    activation_bits="4",
    format="fw4 bw8",
    method="AQ-SGD")

coverage("Tables 2 and 3 give the bandwidth sweep and timing breakdown. The throughput table has no explicit unit. Table 1 is theoretical, and the convergence curves are excluded.")
