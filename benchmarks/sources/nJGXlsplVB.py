# ICLR | nJGXlsplVB

table(
    6, "Table 3",
    [
        {"metric": "NLL contrast","unit": "nats"},
    ],
    [
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "B, 250M tokens","method": "Prob − Weight under MinMax, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.316"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "B, 250M tokens","method": "Prob − Weight under FWM, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.032"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "B, 250M tokens","method": "FWM − MinMax under Weight-STE, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.350"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "B, 250M tokens","method": "FWM − MinMax under Prob-STE, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.067"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "B, 250M tokens","method": "Interaction, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "+0.284"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "A, 2.5B tokens","method": "Prob − Weight under MinMax, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.829"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "A, 2.5B tokens","method": "Prob − Weight under FWM, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.023"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "A, 2.5B tokens","method": "FWM − MinMax under Weight-STE, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.848"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "A, 2.5B tokens","method": "FWM − MinMax under Prob-STE, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.042"),
        ({"model": "124M","benchmark": "FineWebEdu-3B","protocol": "A, 2.5B tokens","method": "Interaction, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "+0.805"),
        ({"model": "1B","benchmark": "WikiText-103","protocol": "C, 100M tokens","method": "Prob − Weight under MinMax, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.074"),
        ({"model": "1B","benchmark": "WikiText-103","protocol": "C, 100M tokens","method": "Prob − Weight under FWM, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.022"),
        ({"model": "1B","benchmark": "WikiText-103","protocol": "C, 100M tokens","method": "FWM − MinMax under Weight-STE, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.159"),
        ({"model": "1B","benchmark": "WikiText-103","protocol": "C, 100M tokens","method": "FWM − MinMax under Prob-STE, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "-0.108"),
        ({"model": "1B","benchmark": "WikiText-103","protocol": "C, 100M tokens","method": "Interaction, K4","notes": "Single-seed CI half-width ≤ 0.0091."}, "+0.051"),
        ({"model": "124M","benchmark": "WikiText-103","protocol": "D, 100M tokens, five seeds","method": "Prob − Weight under MinMax, K4","notes": "95% t-CI [-0.087, -0.054]"}, "-0.071"),
        ({"model": "124M","benchmark": "WikiText-103","protocol": "D, 100M tokens, five seeds","method": "Prob − Weight under FWM, K4","notes": "95% t-CI [-0.028, -0.009]"}, "-0.019"),
        ({"model": "124M","benchmark": "WikiText-103","protocol": "D, 100M tokens, five seeds","method": "FWM − MinMax under Weight-STE, K4","notes": "95% t-CI [-0.193, -0.158]"}, "-0.176"),
        ({"model": "124M","benchmark": "WikiText-103","protocol": "D, 100M tokens, five seeds","method": "FWM − MinMax under Prob-STE, K4","notes": "95% t-CI [-0.138, -0.109]"}, "-0.124"),
        ({"model": "124M","benchmark": "WikiText-103","protocol": "D, 100M tokens, five seeds","method": "Interaction, K4","notes": "95% t-CI [0.030, 0.075]"}, "+0.052"),
    ],

)

coverage("Extracted Table 3 (p. 6). Signed matched K=4 factorial contrasts at the final checkpoint, with corpora from Table 2. These are differences between conditions. Individual loss curves and supplemental scores are omitted. Other tables, figures and appendix results remain outside this extraction.")
