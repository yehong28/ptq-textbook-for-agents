# Q294  Quantized Variational Inference

table(6, "Table 1", [
    {"method":"QVI"},
    {"method":"RQVI"},
], [
    ({"benchmark":"Boston"}, "13% 7%"),
    ({"benchmark":"Fires"}, "3% 1%"),
    ({"benchmark":"Life Expect."}, "0.3% 0.04%"),
],
    metric="Final relative bias",
    direction="lower",
    model="Bayesian linear regression",
    protocol="Best learning rate")

table(6, "Table 1", [
    {},
], [
    ({"model":"Poisson generalized linear model","benchmark":"Frisk"}, "6%"),
    ({"model":"Bayesian neural network","benchmark":"Metro"}, "5%"),
],
    metric="Final relative bias",
    direction="lower",
    method="QVI",
    protocol="Best learning rate")

coverage("Table 1 records relative bias. Frisk and Metro have only a QVI entry. Model assignments follow pages 7–8. Curves in Figures 2–4 are excluded.")
