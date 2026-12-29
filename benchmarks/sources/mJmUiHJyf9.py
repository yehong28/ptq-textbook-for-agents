# ICLR | mJmUiHJyf9

table(
    8, "Table 1",
    [
        {"benchmark": "MMMU","model": "Qwen2.5-VL-7B"},
        {"benchmark": "RWQA","model": "Qwen2.5-VL-7B"},
        {"benchmark": "OCR","model": "Qwen2.5-VL-7B"},
        {"benchmark": "AI2D","model": "Qwen2.5-VL-7B"},
        {"benchmark": "MMMU","model": "InternVL2-8B"},
        {"benchmark": "RWQA","model": "InternVL2-8B"},
        {"benchmark": "OCR","model": "InternVL2-8B"},
        {"benchmark": "AI2D","model": "InternVL2-8B"},
    ],
    [
        ({"method": "Dense","format": "FP16"}, "0.5000 0.6876 0.839 0.8248 0.4811 0.6078 0.621 0.8187"),
        ({"method": "MBQ","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "0.4298 0.6415 0.702 0.7714 0.4279 0.6155 0.715 0.7832"),
        ({"method": "MASQuant","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "0.4433 0.6431 0.714 0.7835 0.4343 0.6379 0.737 0.7947"),
        ({"method": "ImpQuant","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "0.4493 0.6511 0.728 0.7906 0.4451 0.6403 0.739 0.7938"),
        ({"method": "QuantExperts","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "0.4693 0.6504 0.735 0.8017 0.4502 0.6438 0.751 0.8032"),
        ({"method": "TRAQ (Ours)","format": "W4A16","weight_bits": "4","activation_bits": "16"}, "0.4711 0.6797 0.812 0.8212 0.4756 0.6444 0.781 0.8027"),
        ({"method": "MBQ","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "0.4063 0.6304 0.698 0.7438 0.4289 0.6034 0.716 0.7805"),
        ({"method": "MASQuant","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "0.4089 0.6235 0.680 0.7785 0.4378 0.6261 0.740 0.7902"),
        ({"method": "ImpQuant","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "0.4263 0.6315 0.742 0.7656 0.4438 0.6311 0.741 0.7915"),
        ({"method": "QuantExperts","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "0.4366 0.6203 0.754 0.7655 0.4517 0.6276 0.745 0.7706"),
        ({"method": "TRAQ (Ours)","format": "W4A8","weight_bits": "4","activation_bits": "8"}, "0.4512 0.6667 0.802 0.7863 0.4744 0.6442 0.777 0.8147"),
        ({"method": "MBQ","format": "W6A16","weight_bits": "6","activation_bits": "16"}, "0.4606 0.6689 0.801 0.8034 0.4608 0.6289 0.737 0.8023"),
        ({"method": "MASQuant","format": "W6A16","weight_bits": "6","activation_bits": "16"}, "0.4732 0.6704 0.836 0.8225 0.4729 0.6471 0.757 0.8199"),
        ({"method": "ImpQuant","format": "W6A16","weight_bits": "6","activation_bits": "16"}, "0.4744 0.6832 0.834 0.8198 0.4614 0.6511 0.778 0.8027"),
        ({"method": "QuantExperts","format": "W6A16","weight_bits": "6","activation_bits": "16"}, "0.4839 0.6722 0.828 0.8205 0.4715 0.6522 0.783 0.8139"),
        ({"method": "TRAQ (Ours)","format": "W6A16","weight_bits": "6","activation_bits": "16"}, "0.4989 0.6993 0.836 0.8212 0.4767 0.6523 0.783 0.8229"),
        ({"method": "MBQ","format": "W6A8","weight_bits": "6","activation_bits": "8"}, "0.4533 0.6572 0.783 0.7987 0.4519 0.6311 0.729 0.7983"),
        ({"method": "MASQuant","format": "W6A8","weight_bits": "6","activation_bits": "8"}, "0.4587 0.6704 0.824 0.8011 0.4744 0.6431 0.778 0.8180"),
        ({"method": "ImpQuant","format": "W6A8","weight_bits": "6","activation_bits": "8"}, "0.4599 0.6738 0.828 0.8107 0.4618 0.6459 0.778 0.8145"),
        ({"method": "QuantExperts","format": "W6A8","weight_bits": "6","activation_bits": "8"}, "0.4635 0.6647 0.820 0.8088 0.4724 0.6447 0.764 0.8087"),
        ({"method": "TRAQ (Ours)","format": "W6A8","weight_bits": "6","activation_bits": "8"}, "0.4774 0.6780 0.827 0.8170 0.4822 0.6471 0.778 0.8209"),
    ],
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 1 (p. 8). All four weight and activation combinations and the FP16 reference. TRAQ ablations and efficiency measurements are excluded. Other tables, figures and appendix results remain outside this extraction.")
