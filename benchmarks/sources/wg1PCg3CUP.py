# Scaling Laws for Precision
table(7, "Figure 5, labelled fit statistics", [dict(metric="MSE",direction="lower"),dict(metric="R²",direction="higher")], [
    (dict(method="Weight marginal sweep"), "0.0028 0.9655"),
    (dict(method="Joint fit"), "0.0086 0.9006"),
    (dict(method="Combined marginals"), "0.0089 0.8973"),
], model="OLMo-style model suite", benchmark="Dolma V1.7", protocol="Scaling law predictions against actual losses", notes="These measure fit quality across models.")
coverage("No main-body score tables. Figure 5 states fitted loss prediction statistics directly. No per-precision validation losses assigned from the schematic or plotted curves.")
