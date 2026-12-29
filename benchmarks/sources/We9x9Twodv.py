# ICLR | We9x9Twodv

table(
    7, "Table 1",
    [
        {"benchmark": "LIBERO Spatial"},
        {"benchmark": "LIBERO Object"},
        {"benchmark": "LIBERO Goal"},
        {"benchmark": "LIBERO Long"},
        {"benchmark": "LIBERO Mean"},
    ],
    [
        ({"model": "OpenVLA-OFT","method": "BF16"}, "97.6 98.4 97.8 94.4 97.1"),
        ({"method": "QVLA","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "OpenVLA-OFT"}, "96.0 98.6 97.4 95.2 96.8"),
        ({"method": "ActQuant","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "OpenVLA-OFT"}, "96.0 98.2 97.2 95.0 96.6"),
        ({"method": "Ours","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "OpenVLA-OFT"}, "97.2 98.0 97.6 95.0 97.0"),
        ({"method": "SmoothQuant","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "OpenVLA-OFT"}, "95.6 97.2 96.8 92.4 95.5"),
        ({"method": "GPTQ","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "OpenVLA-OFT"}, "97.4 96.8 98.2 92.8 96.3"),
        ({"method": "AWQ","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "OpenVLA-OFT"}, "98.4 96.8 97.2 93.4 96.5"),
        ({"method": "Ours","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "OpenVLA-OFT"}, "97.4 98.2 97.6 94.8 97.0"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA-OFT"}, "77.2 70.0 77.8 68.6 73.4"),
        ({"method": "GPTQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA-OFT"}, "91.4 94.4 92.2 87.8 91.5"),
        ({"method": "AWQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA-OFT"}, "94.2 90.4 72.4 16.8 68.5"),
        ({"method": "Ours","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA-OFT"}, "96.8 97.6 96.8 90.8 95.5"),
        ({"model": "π 0.5","method": "BF16"}, "98.4 98.4 97.6 93.6 97.0"),
        ({"method": "QVLA","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "π 0.5"}, "98.0 97.2 96.4 91.8 95.9"),
        ({"method": "ActQuant","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "π 0.5"}, "98.4 99.4 96.8 91.8 96.6"),
        ({"method": "Ours","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "π 0.5"}, "99.4 99.4 98.6 95.0 98.1"),
        ({"method": "SmoothQuant","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "π 0.5"}, "98.8 99.4 98.2 97.6 98.5"),
        ({"method": "GPTQ","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "π 0.5"}, "99.0 99.6 98.8 94.6 98.0"),
        ({"method": "AWQ","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "π 0.5"}, "98.0 99.2 98.2 95.8 97.8"),
        ({"method": "Ours","format": "W4A8","weight_bits": "4","activation_bits": "8","model": "π 0.5"}, "99.4 98.6 98.0 96.2 98.1"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "π 0.5"}, "93.6 98.8 71.8 58.0 80.6"),
        ({"method": "GPTQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "π 0.5"}, "96.6 99.6 91.4 85.6 93.3"),
        ({"method": "AWQ","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "π 0.5"}, "72.4 94.2 49.4 27.0 60.8"),
        ({"method": "Ours","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "π 0.5"}, "99.4 99.6 98.8 95.8 98.4"),
    ],
    metric="Success rate",
    direction="higher",
)

coverage("Extracted Table 1 (p. 7). The two LIBERO blocks include each BF16 reference. Energy, storage and deltas are omitted. Other tables, figures and appendix results remain outside this extraction.")
