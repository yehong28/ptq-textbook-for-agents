# Q360 | Binarized Diffusion Model for Image Super-Resolution

table(
    9, "Table 2",
    [
        {"metric": "PSNR","direction": "higher","benchmark": "Set5"},
        {"metric": "SSIM","direction": "higher","benchmark": "Set5"},
        {"metric": "LPIPS","direction": "lower","benchmark": "Set5"},
        {"metric": "PSNR","direction": "higher","benchmark": "B100"},
        {"metric": "SSIM","direction": "higher","benchmark": "B100"},
        {"metric": "LPIPS","direction": "lower","benchmark": "B100"},
        {"metric": "PSNR","direction": "higher","benchmark": "Urban100"},
        {"metric": "SSIM","direction": "higher","benchmark": "Urban100"},
        {"metric": "LPIPS","direction": "lower","benchmark": "Urban100"},
        {"metric": "PSNR","direction": "higher","benchmark": "Manga109"},
        {"metric": "SSIM","direction": "higher","benchmark": "Manga109"},
        {"metric": "LPIPS","direction": "lower","benchmark": "Manga109"},
    ],
    [
        ({"method": "Bicubic","model": "Bicubic","protocol": "×2"}, "33.67 0.9303 0.1274 29.55 0.8431 0.2508 26.87 0.8403 0.2064 30.82 0.9349 0.1025"),
        ({"method": "SR3 [54]","model": "SR3","protocol": "×2"}, "36.69 0.9513 0.0310 30.41 0.8683 0.0700 30.29 0.9060 0.0430 35.11 0.9682 0.0161"),
        ({"method": "BNN [19]","model": "BNN","protocol": "×2"}, "13.97 0.5210 0.4529 13.73 0.4553 0.5784 12.75 0.4236 0.5575 9.29 0.3035 0.7489"),
        ({"method": "DoReFa [71]","model": "DoReFa","protocol": "×2"}, "16.43 0.6553 0.2662 16.11 0.5912 0.3972 15.09 0.5495 0.4055 12.35 0.4609 0.5047"),
        ({"method": "XNOR [50]","model": "XNOR","protocol": "×2"}, "32.34 0.8661 0.0782 27.94 0.7548 0.1665 27.47 0.8225 0.1153 31.99 0.9428 0.0326"),
        ({"method": "IRNet [48]","model": "IRNet","protocol": "×2"}, "32.55 0.9340 0.0446 27.76 0.8199 0.1115 26.34 0.8452 0.0913 23.89 0.7621 0.1820"),
        ({"method": "ReActNet [38]","model": "ReActNet","protocol": "×2"}, "34.30 0.9271 0.0351 28.36 0.8158 0.0943 27.43 0.8563 0.0731 32.16 0.9441 0.0379"),
        ({"method": "BBCU [66]","model": "BBCU","protocol": "×2"}, "34.31 0.9281 0.0393 28.39 0.8202 0.0905 28.05 0.8669 0.0620 32.88 0.9508 0.0272"),
        ({"method": "BI-DiffSR (ours)","model": "BI-DiffSR","protocol": "×2"}, "35.68 0.9414 0.0277 29.73 0.8478 0.0682 28.97 0.8815 0.0522 33.99 0.9601 0.0172"),
        ({"method": "Bicubic","model": "Bicubic","protocol": "×4"}, "28.43 0.8111 0.3398 25.95 0.6678 0.5244 23.14 0.6579 0.4729 24.90 0.7876 0.3210"),
        ({"method": "SR3 [54]","model": "SR3","protocol": "×4"}, "31.03 0.8798 0.1127 26.11 0.6933 0.2247 25.52 0.7702 0.1438 28.77 0.8854 0.0646"),
        ({"method": "BNN [19]","model": "BNN","protocol": "×4"}, "12.21 0.3103 0.8310 12.30 0.2128 0.9519 11.30 0.2191 0.9592 8.96 0.1833 1.0117"),
        ({"method": "DoReFa [71]","model": "DoReFa","protocol": "×4"}, "10.40 0.246 0.9855 9.78 0.1709 1.0793 8.79 0.1614 1.1186 7.52 0.1464 1.1169"),
        ({"method": "XNOR [50]","model": "XNOR","protocol": "×4"}, "28.06 0.8274 0.1381 25.25 0.6552 0.3101 23.13 0.6647 0.2564 23.84 0.7839 0.1559"),
        ({"method": "IRNet [48]","model": "IRNet","protocol": "×4"}, "15.52 0.3514 0.7548 16.38 0.3121 0.7072 15.23 0.3043 0.7068 11.82 0.2442 0.8354"),
        ({"method": "ReActNet [38]","model": "ReActNet","protocol": "×4"}, "29.23 0.8362 0.1472 23.56 0.5670 0.3339 22.32 0.6440 0.2276 25.32 0.7854 0.1721"),
        ({"method": "BBCU [66]","model": "BBCU","protocol": "×4"}, "25.44 0.7795 0.1650 21.46 0.5472 0.3206 20.52 0.6293 0.2290 23.02 0.7966 0.1496"),
        ({"method": "BI-DiffSR (ours)","model": "BI-DiffSR","protocol": "×4"}, "29.63 0.8374 0.1109 25.84 0.6779 0.2754 24.11 0.7177 0.1823 26.95 0.8548 0.0889"),
    ],

)

coverage("Extracted Table 2 (p. 9). The two scale blocks retain all four datasets. Parameter and operation counts and component ablations remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
