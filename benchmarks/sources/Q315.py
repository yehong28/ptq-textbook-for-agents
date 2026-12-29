# Q315  Quantized Training of Gradient Boosting Decision Trees

table(8, "Table 2", [
    {"benchmark":"Higgs","metric":"AUC","direction":"higher"},
    {"benchmark":"Epsilon","metric":"AUC","direction":"higher"},
    {"benchmark":"Kitsune","metric":"AUC","direction":"higher"},
    {"benchmark":"Criteo","metric":"AUC","direction":"higher"},
    {"benchmark":"Bosch","metric":"AUC","direction":"higher"},
    {"benchmark":"Year","metric":"RMSE","direction":"lower"},
    {"benchmark":"Yahoo LTR","metric":"NDCG@10","direction":"higher"},
    {"benchmark":"LETOR","metric":"NDCG@10","direction":"higher"},
], [
    ({"method":"XGBoost"}, "0.845778 0.950210 0.948329 0.802030 0.706423 8.954460 0.794919 0.505058"),
    ({"method":"CatBoost"}, "0.845425 0.943211 0.944557 0.803150 0.687795 8.951745 0.794215 0.519952"),
    ({"method":"LightGBM"}, "0.845694 0.950203 0.950561 0.803791 0.703471 8.956278 0.793792 0.524191"),
    ({"method":"2-bit SRrefit"}, "0.845587 0.949472 0.952703 0.803293 0.700040 8.953388 0.788579 0.519067"),
    ({"method":"3-bit SRrefit"}, "0.845725 0.949884 0.951309 0.803768 0.702025 8.937374 0.791077 0.522220"),
    ({"method":"4-bit SRrefit"}, "0.845507 0.950049 0.950911 0.803783 0.702959 8.942898 0.792664 0.523702"),
    ({"method":"5-bit SRrefit"}, "0.845706 0.950298 0.949229 0.803766 0.703242 8.948542 0.793166 0.524616"),
    ({"method":"2-bit SRno refit"}, "0.846713 0.944509 0.952974 0.803750 0.701399 9.112302 0.764862 0.486193"),
    ({"method":"3-bit SRno refit"}, "0.846040 0.949593 0.951385 0.803922 0.702460 8.990034 0.780041 0.507689"),
    ({"method":"4-bit SRno refit"}, "0.845816 0.950127 0.951197 0.803812 0.704053 8.955256 0.787575 0.515767"),
    ({"method":"5-bit SRno refit"}, "0.845842 0.950275 0.949794 0.803790 0.702717 8.952768 0.791631 0.520900"),
    ({"method":"2-bit RNrefit"}, "0.795991 0.889149 0.962201 0.779906 0.685407 9.429014 0.765103 0.454512"),
    ({"method":"3-bit RNrefit"}, "0.830506 0.944329 0.966606 0.782732 0.688372 9.062854 0.772364 0.476874"),
    ({"method":"4-bit RNrefit"}, "0.840747 0.949946 0.961938 0.795803 0.691163 8.968694 0.777347 0.487394"),
    ({"method":"5-bit RNrefit"}, "0.843820 0.950457 0.962427 0.802438 0.698529 8.952418 0.784333 0.494828"),
    ({"method":"2-bit RNno refit"}, "0.836683 0.925220 0.946016 0.768338 0.695089 10.685840 0.632058 0.203732"),
    ({"method":"3-bit RNno refit"}, "0.843482 0.946850 0.940961 0.791709 0.697933 9.377560 0.732487 0.350127"),
    ({"method":"4-bit RNno refit"}, "0.845788 0.949676 0.949228 0.802689 0.702767 8.969828 0.765432 0.437317"),
    ({"method":"5-bit RNno refit"}, "0.845765 0.950307 0.952420 0.803645 0.695559 8.965400 0.782608 0.485752"),
],
    model="Gradient boosted decision trees",
    notes="Metrics follow Table 1.")

coverage("Table 2 includes all task scores and rounding/refitting settings. Dataset sizes and timing breakdowns are excluded.")
