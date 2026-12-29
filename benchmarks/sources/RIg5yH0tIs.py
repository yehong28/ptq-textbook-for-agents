# ICLR | RIg5yH0tIs

table(
    7, "Table 2",
    [
        {"benchmark": "LIBERO Spatial"},
        {"benchmark": "LIBERO Object"},
        {"benchmark": "LIBERO Goal"},
        {"benchmark": "LIBERO Long"},
        {"benchmark": "LIBERO Avg."},
    ],
    [
        ({"method": "FP Model","format": "–","model": "π 0.5","protocol": "10 diffusion steps"}, "0.994 0.988 0.978 0.922 0.971"),
        ({"method": "MBQ","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "π 0.5","protocol": "10 diffusion steps"}, "0.980 0.968 0.972 0.920 0.960"),
        ({"method": "QCache-VLA","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "π 0.5","protocol": "10 diffusion steps"}, "0.992 0.984 0.980 0.924 0.970"),
        ({"method": "EfficientVLA ∗","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "π 0.5","protocol": "2 diffusion steps"}, "0.950 0.960 0.924 0.846 0.920"),
        ({"method": "QCache-VLA","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "π 0.5","protocol": "2 diffusion steps"}, "0.986 0.982 0.984 0.910 0.966"),
        ({"method": "FP Model","format": "–","model": "OpenVLA-oft"}, "0.972 0.974 0.958 0.942 0.962"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA-oft"}, "0.932 0.982 0.972 0.924 0.952"),
        ({"method": "MBQ","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA-oft"}, "0.924 0.978 0.966 0.936 0.951"),
        ({"method": "QCache-VLA","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA-oft"}, "0.978 0.980 0.968 0.944 0.968"),
    ],
    metric="Success rate",
    direction="higher",
)

coverage("Extracted Table 2 (p. 7). EfficientVLA is combined with MBQ. Parenthetical changes, RoboTwin and the component ablation are omitted. Other tables, figures and appendix results remain outside this extraction.")
