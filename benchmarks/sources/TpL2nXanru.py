# ICLR | TpL2nXanru

table(
    7, "Table 1",
    [
        {"benchmark": "LIBERO Spatial","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Object","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Goal","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Long","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Avg.","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO","metric": "Memory","unit": "GB","direction": "lower"},
    ],
    [
        ({"method": "FP Model","model": "OpenVLA"}, "84.7% 88.4% 79.2% 53.7% 76.5% 15.2"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA"}, "84.2% 87.8% 77.8% 53.2% 75.8% 7.4"),
        ({"method": "OmniQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA"}, "82.6% 86.2% 74.8% 51.7% 73.8% 7.8"),
        ({"method": "QVLA","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA","mixed_precision": "Adaptive per-channel bits, average setting"}, "85.2% 88.0% 77.6% 54.2% 76.3% 7.1"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA"}, "69.2% 73.2% 69.6% 40.9% 63.2% 4.7"),
        ({"method": "OmniQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA"}, "82.2% 85.4% 75.4% 50.3% 73.3% 5.4"),
        ({"method": "QVLA","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA","mixed_precision": "Adaptive per-channel bits, average setting"}, "84.4% 87.6% 78.8% 53.0% 76.0% 4.3"),
        ({"method": "FP Model","model": "OpenVLA-OFT"}, "97.6% 98.4% 97.9% 94.5% 97.1% 15.4"),
        ({"method": "SmoothQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA-OFT"}, "96.4% 97.8% 95.4% 94.3% 96.0% 7.7"),
        ({"method": "OmniQuant","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA-OFT"}, "95.4% 96.2% 93.0% 92.6% 94.3% 8.0"),
        ({"method": "QVLA","format": "W8A8","weight_bits": "8","activation_bits": "8","model": "OpenVLA-OFT","mixed_precision": "Adaptive per-channel bits, average setting"}, "97.2% 98.2% 95.8% 94.3% 96.4% 7.2"),
        ({"method": "SmoothQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA-OFT"}, "77.2% 70.0% 77.8% 68.6% 73.4% 4.9"),
        ({"method": "OmniQuant","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA-OFT"}, "95.0% 94.4% 94.0% 92.0% 93.9% 5.7"),
        ({"method": "QVLA","format": "W4A4","weight_bits": "4","activation_bits": "4","model": "OpenVLA-OFT","mixed_precision": "Adaptive per-channel bits, average setting"}, "96.2% 97.6% 96.4% 93.8% 96.0% 4.5"),
    ],

)

table(
    8, "Table 2",
    [
        {"benchmark": "LIBERO Spatial","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Object","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Goal","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Long","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO Avg.","metric": "Success rate","direction": "higher"},
        {"benchmark": "LIBERO","metric": "Memory","unit": "GB","direction": "lower"},
    ],
    [
        ({"method": "FP Model","model": "OpenVLA"}, "84.7% 88.4% 79.2% 53.7% 76.5% 15.2"),
        ({"method": "AWQ","format": "W8A16","weight_bits": "8","activation_bits": "16","model": "OpenVLA"}, "82.3% 87.2% 74.6% 50.7% 73.7% 7.6"),
        ({"method": "QVLA","format": "W8A16","weight_bits": "8","activation_bits": "16","model": "OpenVLA","mixed_precision": "Adaptive per-channel bits, average setting"}, "86.2% 88.4% 79.4% 53.1% 76.8% 7.2"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "OpenVLA"}, "80.0% 81.2% 74.6% 47.2% 70.8% 5.0"),
        ({"method": "QVLA","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "OpenVLA","mixed_precision": "Adaptive per-channel bits, average setting"}, "86.0% 88.6% 78.4% 52.8% 76.5% 4.3"),
        ({"method": "FP Model","model": "OpenVLA-OFT"}, "97.6% 98.4% 97.9% 94.5% 97.1% 15.4"),
        ({"method": "AWQ","format": "W8A16","weight_bits": "8","activation_bits": "16","model": "OpenVLA-OFT"}, "95.2% 96.8% 95.4% 93.1% 95.1% 8.0"),
        ({"method": "QVLA","format": "W8A16","weight_bits": "8","activation_bits": "16","model": "OpenVLA-OFT","mixed_precision": "Adaptive per-channel bits, average setting"}, "97.4% 98.6% 97.2% 94.6% 97.0% 7.4"),
        ({"method": "AWQ","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "OpenVLA-OFT"}, "93.0% 92.4% 93.8% 90.7% 92.5% 5.2"),
        ({"method": "QVLA","format": "W4A16","weight_bits": "4","activation_bits": "16","model": "OpenVLA-OFT","mixed_precision": "Adaptive per-channel bits, average setting"}, "97.0% 98.4% 96.8% 94.4% 96.7% 4.5"),
    ],

)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8). Tables 1 and 2 compare weight-activation and weight-only settings. Speedups, changes and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
