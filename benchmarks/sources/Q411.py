# Q411 | QSCA: Quantization with Self-Compensating Auxiliary for Monocular Depth Estimation

table(
    6, "Table 1",
    [
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-B"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-B"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32"}, "0.9720 0.0525 0.9791 0.0459 0.9736 0.0513 0.9770 0.0460"),
        ({"method": "MinMax [14]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.5024 0.2728 0.1972 1.5735 0.4873 0.2815 0.1102 2.3712"),
        ({"method": "Percentile [44]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.6542 0.2006 0.5430 0.2522 0.6675 0.1935 0.5379 0.2543"),
        ({"method": "BRECQ [17]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.5395 0.2535 0.4692 0.2886 0.5042 0.2714 0.4646 0.2910"),
        ({"method": "QDrop [18]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.7166 0.1742 0.5785 0.2334 0.7115 0.1773 0.5794 0.2332"),
        ({"method": "Ours","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.8097 0.1377 0.6845 0.1875 0.8151 0.1361 0.6845 0.1875"),
        ({"method": "MinMax [14]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.5632 0.2417 0.4973 0.2748 0.5324 0.2599 0.4738 0.2866"),
        ({"method": "Percentile [44]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.8837 0.1050 0.9071 0.0958 0.9196 0.0891 0.9355 0.0831"),
        ({"method": "BRECQ [17]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.5786 0.2337 0.5542 0.2462 0.5269 0.2611 0.5084 0.2697"),
        ({"method": "QDrop [18]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.6369 0.2071 0.6987 0.1823 0.7285 0.1700 0.7619 0.1560"),
        ({"method": "Ours","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.9333 0.0810 0.9441 0.0739 0.9450 0.0757 0.9468 0.0726"),
    ],
    benchmark="NYUv2",
    shots="0",
    protocol="Relative depth estimation",
)

table(
    6, "Table 2",
    [
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-B"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-B"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32"}, "0.9369 0.0818 0.9396 0.0804 0.9340 0.0832 0.9389 0.0814"),
        ({"method": "MinMax [14]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3441 0.3770 0.2058 1.9612 0.3423 0.3938 0.0832 4.4358"),
        ({"method": "Percentile [44]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.4099 0.3418 0.3327 0.3876 0.3780 0.3668 0.3275 0.3932"),
        ({"method": "BRECQ [17]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3522 0.3719 0.3160 0.3989 0.3344 0.3906 0.3175 0.3990"),
        ({"method": "QDrop [18]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3234 0.3934 0.3338 0.3855 0.3748 0.3620 0.4082 0.3412"),
        ({"method": "Ours","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.7273 0.1874 0.6203 0.2365 0.6794 0.2067 0.6174 0.2296"),
        ({"method": "MinMax [14]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.4467 0.3290 0.3586 0.3769 0.3609 0.3744 0.3161 0.3982"),
        ({"method": "Percentile [44]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.8558 0.1269 0.7580 0.1687 0.8613 0.1283 0.7219 0.1866"),
        ({"method": "BRECQ [17]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.5223 0.2851 0.4035 0.3529 0.4320 0.3332 0.4093 0.3497"),
        ({"method": "QDrop [18]","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.6052 0.2408 0.5897 0.2611 0.5351 0.2790 0.5268 0.3037"),
        ({"method": "Ours","format": "4/6","weight_bits": "4","activation_bits": "6"}, "0.8857 0.1161 0.8722 0.1174 0.8893 0.1124 0.8873 0.1067"),
    ],
    benchmark="KITTI",
    shots="0",
    protocol="Relative depth estimation",
)

table(
    7, "Table 3",
    [
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-B"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-B"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32"}, "0.7304 0.2296 0.7539 0.2281 0.6974 0.2680 0.7111 0.2576"),
        ({"method": "MinMax [14]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3217 0.4751 0.0069 54.2156 0.3101 0.4998 0.1727 6.1550"),
        ({"method": "Percentile [44]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3585 0.4745 0.3654 0.4677 0.3772 0.4693 0.3237 0.4801"),
        ({"method": "BRECQ [17]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3123 0.4787 0.3085 0.4820 0.3055 0.4816 0.3008 0.4821"),
        ({"method": "QDrop [18]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3181 0.4991 0.3106 0.4867 0.3184 0.4948 0.3151 0.4882"),
        ({"method": "Ours","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.3884 0.4531 0.4059 0.4781 0.3919 0.4474 0.4070 0.4679"),
    ],
    benchmark="Sintel",
    shots="0",
    protocol="Relative depth estimation",
)

table(
    7, "Table 3",
    [
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-B"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-B"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32"}, "0.9652 0.0584 0.9741 0.0513 0.9701 0.0548 0.9791 0.0467"),
        ({"method": "MinMax [14]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.5264 0.2754 0.2070 3.0313 0.5078 0.2872 0.0833 5.4311"),
        ({"method": "Percentile [44]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.6290 0.2186 0.5935 0.2380 0.6456 0.2148 0.5720 0.2491"),
        ({"method": "BRECQ [17]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.5082 0.2829 0.4874 0.2958 0.4962 0.2920 0.4870 0.2963"),
        ({"method": "QDrop [18]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.6069 0.2351 0.5373 0.2706 0.6186 0.2288 0.5341 0.2697"),
        ({"method": "Ours","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.7332 0.1791 0.6309 0.2241 0.6791 0.1983 0.6298 0.2197"),
    ],
    benchmark="ETH3D",
    shots="0",
    protocol="Relative depth estimation",
)

table(
    7, "Table 3",
    [
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v1 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v1 ViT-B"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-S"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-S"},
        {"metric": "δ1","direction": "higher","model": "Depth Anything v2 ViT-B"},
        {"metric": "AbsRel","direction": "lower","model": "Depth Anything v2 ViT-B"},
    ],
    [
        ({"method": "FP","format": "32/32","weight_bits": "32","activation_bits": "32"}, "0.9413 0.0753 0.9474 0.0745 0.9426 0.0721 0.9498 0.0701"),
        ({"method": "MinMax [14]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.6687 0.2110 0.1070 13.8008 0.6596 0.2154 0.1647 11.9492"),
        ({"method": "Percentile [44]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.7347 0.1862 0.6845 0.2038 0.7459 0.1830 0.7027 0.2019"),
        ({"method": "BRECQ [17]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.6755 0.2079 0.6464 0.2201 0.6538 0.2173 0.6441 0.2211"),
        ({"method": "QDrop [18]","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.7275 0.1864 0.6819 0.2058 0.7279 0.1848 0.6777 0.2062"),
        ({"method": "Ours","format": "4/4","weight_bits": "4","activation_bits": "4"}, "0.8033 0.1513 0.7099 0.1997 0.8135 0.1463 0.7094 0.1947"),
    ],
    benchmark="DIODE",
    shots="0",
    protocol="Relative depth estimation",
)

coverage("Extracted Table 1 (p. 6), Table 2 (p. 6), Table 3 (p. 7). Five depth datasets with both model versions and both encoders. Later ablation studies are omitted. Other tables, figures and appendix results remain outside this extraction.")
