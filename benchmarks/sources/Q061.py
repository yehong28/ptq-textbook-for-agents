# Energy-Efficient Gaussian Processes Using Low-Precision Arithmetic
cols=[dict(metric=m) for m in ["Δ Train RMSE","Δ Test RMSE","Δ Test uncertainty calibration"]]+[dict(metric="Δ Energy",unit="%")]
table(6,"Table 1",cols,[
    (dict(benchmark="fr",format="Precision 3"), "0.50 0.03 −0.14 −98.38"),
    (dict(benchmark="fr",format="Precision 8"), "0.01 0.00 0.00 −89.01"),
    (dict(benchmark="wn",format="Precision 3 (2/5)"), "56.08 49.27 0.64 −98.38"),
    (dict(benchmark="wn",format="Precision 8"), "0.04 0.01 −0.02 −89.01"),
    (dict(benchmark="st",format="Precision 4"), "0.88 0.50 −0.28 −91.21"),
    (dict(benchmark="st",format="Precision 8"), "0.02 0.01 −0.01 −88.98"),
    (dict(benchmark="mv",format="Precision 3 (4/5)"), "1.53 0.89 −0.23 −98.38"),
    (dict(benchmark="mv",format="Precision 8"), "0.02 0.01 −0.01 −89.01"),
    (dict(benchmark="pl",format="Precision 4 (4/5)"), "4.17 3.34 −0.07 −91.20"),
    (dict(benchmark="pl",format="Precision 8"), "0.04 0.00 −0.03 −88.97"),
    (dict(benchmark="ch",format="Precision 4 (1/5)"), "144.37 144.82 0.59 −91.25"),
    (dict(benchmark="ch",format="Precision 5 (4/5)"), "2.82 2.77 0.33 −94.64"),
    (dict(benchmark="ch",format="Precision 14"), "−0.03 −0.02 0.01 −75.99"),
    (dict(benchmark="ch",format="Precision 24 (4/5)"), "−0.03 0.00 −0.01 −70.19"),
    (dict(benchmark="ch",format="Precision 34 (4/5)"), "−0.02 −0.01 0.00 −40.11"),
    (dict(benchmark="ch",format="Precision 44"), "−0.03 0.01 −0.01 −22.22"),
],method="Conjugate gradient",model="Gaussian process regression",notes="Deltas against double precision. Fractions indicate stable runs out of five.")
table(7,"Table 2",cols,[
    (dict(benchmark="fr",format="Precision 3 (4/5)"), "0.12 0.04 −0.09 −98.30"),
    (dict(benchmark="fr",format="Precision 8"), "0.01 −0.02 0.01 −88.94"),
    (dict(benchmark="wn",format="Precision 3 (3/5)"), "0.30 0.06 −0.15 −98.26"),
    (dict(benchmark="wn",format="Precision 8"), "0.02 −0.02 0.01 −88.90"),
    (dict(benchmark="st",format="Precision 3 (4/5)"), "0.27 0.07 −0.23 −98.06"),
    (dict(benchmark="st",format="Precision 8"), "0.02 −0.01 0.01 −88.73"),
    (dict(benchmark="mv",format="Precision 4 (4/5)"), "0.13 0.00 −0.12 −91.16"),
    (dict(benchmark="mv",format="Precision 8"), "0.01 0.00 −0.01 −88.94"),
    (dict(benchmark="pl",format="Precision 14"), "0.00 0.00 −0.01 −75.16"),
    (dict(benchmark="pl",format="Precision 24 (4/5)"), "0.00 0.00 0.00 −71.09"),
    (dict(benchmark="ch",format="Precision 24"), "0.00 0.05 −0.01 −70.30"),
    (dict(benchmark="ch",format="Precision 34"), "0.00 0.01 −0.03 −40.02"),
],method="Cholesky decomposition",model="Gaussian process regression",notes="Deltas against double precision. Fractions indicate stable runs out of five.")
coverage("Tables 1–2 train and test error changes, calibration changes and energy deltas. Omits conditioning, operation shares and empty reference deltas.")
