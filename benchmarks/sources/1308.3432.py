# The right panel of Figure 2 is a printed numeric table.
cols=[dict(metric="training criterion",split="train"),dict(metric="classification error",split="validation",direction="lower",unit="%"),
      dict(metric="classification error",split="test",direction="lower",unit="%")]
table(8,"Figure 2 (right)",cols,[(dict(method=m),v) for m,v in [
    ("Noisy Rectifier","6.7e-4 1.52 1.87"),("Straight-through","3.3e-3 1.42 1.39"),("Smooth Times Stoch.","4.4e-3 1.86 1.96"),
    ("Stoch. Binary Neuron","9.9e-3 1.78 1.89"),("Baseline Rectifier","6.3e-5 1.66 1.60"),("Baseline Sigmoid+Noise","1.8e-3 1.88 1.87"),("Baseline Sigmoid","3.2e-3 1.97 1.92")]],
    benchmark="MNIST",model="Conditional computation network",notes="Gradient estimator comparison. Stochastic models use a threshold in a deterministic counterpart for evaluation. Sigmoid baselines have a different parameter budget.")
coverage("Printed training criteria and MNIST validation and test errors, Figure 2 right. No bit widths assigned to the gradient estimators. Left panel traces not digitized.")
