# ICLR | RSvBc8XlqY

table(
    8, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "NFE","direction": "lower"},
    ],
    [
        ({"method": "DDPM (reported)","model": "DDPM"}, "7.48 274"),
        ({"method": "OT-FM (reported)","model": "OT-FM"}, "6.35 142"),
        ({"method": "VP-FM (reported)","model": "VP-FM"}, "8.06 183"),
        ({"method": "S.I. (reported)","model": "S.I."}, "10.27 -"),
        ({"method": "OT-FM (reproduced)","model": "OT-FM"}, "11.527 139.83"),
        ({"method": "VP-FM (Tong et al.)","model": "VP-FM"}, "4.335 525.92"),
        ({"method": "OT-FM (Tong et al.)","model": "OT-FM"}, "3.655 143.00"),
        ({"method": "S.I. (Tong et al.)","model": "S.I."}, "4.009 146.12"),
        ({"method": "I-CFM (Tong et al.)","model": "I-CFM"}, "3.659 146.42"),
        ({"method": "OT-CFM (Tong et al.)","model": "OT-CFM"}, "3.577 133.94"),
        ({"method": "I-CFM (matched baseline)","model": "I-CFM","training": "150k updates"}, "3.8241 256"),
        ({"method": "LHFM-I (ours)","model": "LHFM-I","training": "150k updates"}, "3.5809 256"),
    ],
    benchmark="CIFAR-10",
    protocol="Unconditional generation",
)

table(
    9, "Table 3",
    [
        {"metric": "MSE","direction": "lower"},
        {"metric": "MAE","direction": "lower"},
        {"metric": "SSIM","direction": "higher"},
    ],
    [
        ({"method": "ConvLSTM (Shi et al., 2015)","model": "ConvLSTM"}, "103.3 182.9 0.707"),
        ({"method": "PredRNN (Wang et al., 2017)","model": "PredRNN"}, "56.8 126.1 0.867"),
        ({"method": "PredRNN++ (Wang et al., 2018)","model": "PredRNN++"}, "46.5 106.8 0.898"),
        ({"method": "MIM (Wang et al., 2019b)","model": "MIM"}, "44.2 101.1 0.910"),
        ({"method": "E3D-LSTM (Wang et al., 2019a)","model": "E3D-LSTM"}, "41.3 86.4 0.910"),
        ({"method": "PhyDNet (Le Guen & Thome, 2020)","model": "PhyDNet"}, "24.4 70.3 0.947"),
        ({"method": "MAU (Chang et al., 2021)","model": "MAU"}, "27.6 86.5 0.937"),
        ({"method": "PredRNNv2 (Wang et al., 2022)","model": "PredRNNv2"}, "48.4 129.8 0.891"),
        ({"method": "SwinLSTM (Tang et al., 2023)","model": "SwinLSTM"}, "17.7 - 0.962"),
        ({"method": "LHFM-V (ours)","model": "LHFM-V"}, "18.6 62.5 0.958"),
    ],
    benchmark="Moving MNIST",
    protocol="Recurrent video prediction",
)

coverage("Extracted Table 2 (p. 8), Table 3 (p. 9). These are generation and prediction benchmarks. Only the final two CIFAR-10 runs share the matched training protocol. Moving MNIST parameter and FLOP counts are omitted. Other tables, figures and appendix results remain outside this extraction.")
