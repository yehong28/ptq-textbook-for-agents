# Vector Quantization Pretraining for EEG Time Series with Random Projection and Phase Alignment
table(7,"Table 1",[dict(metric=m,protocol=t) for m in ["Detection AUROC","Classification weighted F1"] for t in ["12-s","60-s"]],[
    (dict(method="DCRNN",model="DCRNN"), "0.836 0.753 0.603 0.478"),
    (dict(method="TIMESNET",model="TIMESNET"), "0.845 0.713 0.504 0.475"),
    (dict(method="MAE",model="MAE"), "0.799 0.747 0.592 0.585"),
    (dict(method="PATCHTST",model="PATCHTST"), "0.866 0.834 0.607 0.554"),
    (dict(method="SIMMTM",model="SIMMTM"), "0.653 0.637 0.491 0.455"),
    (dict(method="VQ-MTM",model="VQ-MTM"), "0.887 0.904 0.620 0.615"),
],benchmark="TUSZ",direction="higher")
table(7,"Table 2",[dict(protocol=t) for t in ["12-s","60-s"]],[
    (dict(method="DCRNN",model="DCRNN"), "0.806 0.772"),
    (dict(method="TIMESNET",model="TIMESNET"), "0.863 0.853"),
    (dict(method="MAE",model="MAE"), "0.852 0.841"),
    (dict(method="PATCHTST",model="PATCHTST"), "0.858 0.847"),
    (dict(method="SIMMTM",model="SIMMTM"), "0.724 0.697"),
    (dict(method="BIOT",model="BIOT"), "0.849 0.865"),
    (dict(method="VQ-MTM",model="VQ-MTM"), "0.868 0.871"),
],benchmark="TUAB",metric="Detection AUROC",direction="higher")
coverage("Tables 1 and 2 on EEG representation pretraining. Omits improvement rows and channel/phase ablations.")
