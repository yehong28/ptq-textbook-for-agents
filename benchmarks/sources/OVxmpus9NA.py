# ICLR | OVxmpus9NA

table(
    8, "Table 1",
    [
        {"metric": "Rouge-L","direction": "higher"},
        {"metric": "BERTScore","direction": "higher"},
    ],
    [
        ({"model": "Vicuna-7B","method": "Baseline-l","effective_bits": "2"}, "8.30 78.4"),
        ({"model": "Vicuna-7B","method": "Baseline-h","effective_bits": "3"}, "24.2 86.9"),
        ({"model": "Vicuna-7B","method": "DNS","effective_bits": "2.39"}, "24.2 86.8"),
        ({"model": "Vicuna-7B","method": "PMPD-Static","effective_bits": "2.39"}, "24.3 87.0"),
        ({"model": "Vicuna-7B","method": "PMPD-Learned","effective_bits": "2.43"}, "24.0 86.7"),
        ({"model": "MobileLlaMA","method": "Baseline-l","effective_bits": "3"}, "16.3 83.3"),
        ({"model": "MobileLlaMA","method": "Baseline-h","effective_bits": "4"}, "17.2 83.5"),
        ({"model": "MobileLlaMA","method": "DNS","effective_bits": "3.37"}, "17.4 83.5"),
        ({"model": "MobileLlaMA","method": "PMPD-Static","effective_bits": "3.37"}, "17.6 83.7"),
        ({"model": "MobileLlaMA","method": "PMPD-Learned","effective_bits": "3.19"}, "16.6 83.2"),
        ({"model": "Phi-1.5","method": "Baseline-l","effective_bits": "3"}, "13.4 82.4"),
        ({"model": "Phi-1.5","method": "Baseline-h","effective_bits": "4"}, "16.2 84.0"),
        ({"model": "Phi-1.5","method": "DNS","effective_bits": "3.71"}, "12.4 81.8"),
        ({"model": "Phi-1.5","method": "PMPD-Static","effective_bits": "3.71"}, "16.2 84.0"),
        ({"model": "Phi-1.5","method": "PMPD-Learned","effective_bits": "3.09"}, "15.5 83.4"),
    ],
    benchmark="CNN/DM",
)

table(
    8, "Table 1",
    [
        {"metric": "Rouge-L","direction": "higher"},
        {"metric": "BERTScore","direction": "higher"},
    ],
    [
        ({"model": "Vicuna-7B","method": "Baseline-l","effective_bits": "2"}, "10.2 75.5"),
        ({"model": "Vicuna-7B","method": "Baseline-h","effective_bits": "3"}, "24.4 88.2"),
        ({"model": "Vicuna-7B","method": "DNS","effective_bits": "2.0"}, "- -"),
        ({"model": "Vicuna-7B","method": "PMPD-Static","effective_bits": "2.0"}, "25.0 88.2"),
        ({"model": "Vicuna-7B","method": "PMPD-Learned","effective_bits": "2.74"}, "24.5 88.2"),
        ({"model": "MobileLlaMA","method": "Baseline-l","effective_bits": "3"}, "15.8 84.1"),
        ({"model": "MobileLlaMA","method": "Baseline-h","effective_bits": "4"}, "16.8 84.9"),
        ({"model": "MobileLlaMA","method": "DNS","effective_bits": "3.21"}, "14.7 84.4"),
        ({"model": "MobileLlaMA","method": "PMPD-Static","effective_bits": "3.0"}, "17.0 85.0"),
        ({"model": "MobileLlaMA","method": "PMPD-Learned","effective_bits": "3.21"}, "17.1 85.0"),
        ({"model": "Phi-1.5","method": "Baseline-l","effective_bits": "3"}, "15.3 85.1"),
        ({"model": "Phi-1.5","method": "Baseline-h","effective_bits": "4"}, "18.0 86.1"),
        ({"model": "Phi-1.5","method": "DNS","effective_bits": "3.30"}, "16.1 85.7"),
        ({"model": "Phi-1.5","method": "PMPD-Static","effective_bits": "3.30"}, "18.1 86.2"),
        ({"model": "Phi-1.5","method": "PMPD-Learned","effective_bits": "3.52"}, "17.9 86.1"),
    ],
    benchmark="Dialogsum",
)

table(
    8, "Table 1",
    [
        {"metric": "BLEU","direction": "higher"},
        {"metric": "SacreBLEU","direction": "higher"},
    ],
    [
        ({"model": "Vicuna-7B","method": "Baseline-l","effective_bits": "2"}, "1.2 1.2"),
        ({"model": "Vicuna-7B","method": "Baseline-h","effective_bits": "3"}, "31.6 31.6"),
        ({"model": "Vicuna-7B","method": "DNS","effective_bits": "2.68"}, "27.6 27.6"),
        ({"model": "Vicuna-7B","method": "PMPD-Static","effective_bits": "2.68"}, "31.0 31.1"),
        ({"model": "Vicuna-7B","method": "PMPD-Learned","effective_bits": "2.37"}, "29.9 29.9"),
        ({"model": "MobileLlaMA","method": "Baseline-l","effective_bits": "3"}, "9.8 9.83"),
        ({"model": "MobileLlaMA","method": "Baseline-h","effective_bits": "4"}, "12.7 12.7"),
        ({"model": "MobileLlaMA","method": "DNS","effective_bits": "3.65"}, "12.0 12.0"),
        ({"model": "MobileLlaMA","method": "PMPD-Static","effective_bits": "3.65"}, "12.6 12.6"),
        ({"model": "MobileLlaMA","method": "PMPD-Learned","effective_bits": "3.48"}, "11.8 11.8"),
        ({"model": "Zephyr-3B","method": "Baseline-l","effective_bits": "3"}, "21.1 21.1"),
        ({"model": "Zephyr-3B","method": "Baseline-h","effective_bits": "4"}, "30.4 30.4"),
        ({"model": "Zephyr-3B","method": "DNS","effective_bits": "3.34"}, "28.2 28.2"),
        ({"model": "Zephyr-3B","method": "PMPD-Static","effective_bits": "3.0"}, "29.7 29.7"),
        ({"model": "Zephyr-3B","method": "PMPD-Learned","effective_bits": "3.34"}, "29.8 29.8"),
    ],
    benchmark="IWSLT",
)

coverage("Extracted Table 1 (p. 8). The printed average bitwidth varies across decoding schedules. The MT-Bench and GPU speedup comparisons are omitted. Other tables, figures and appendix results remain outside this extraction.")
