"""Check a quantizer scoring identity. Requires NumPy. No model data.
Each of 256 independent inputs supplies 16 groups of 16 channels.
Inside a group, each candidate is represented by its fixed residual vector.
These are random residuals, not actual NVFP4 tensors or accuracy evaluations.
"""
import numpy as np

def main():
    rng = np.random.default_rng(20261226)
    mismatches = changed = 0
    for _ in range(256):
        x = rng.standard_normal((128, 256))
        errors = rng.standard_normal((16, 16, 16))
        curvature = np.diag(x.T @ x).reshape(16, 16)
        energy = np.mean(x**2, axis=0).reshape(16, 16)
        np.testing.assert_allclose(curvature, len(x) * energy, rtol=1e-12)
        def best(h):
            return (errors**2 * h[:, None, :]).sum(axis=-1).argmin(axis=1)
        by_hessian = best(curvature)
        mismatches += np.count_nonzero(by_hessian != best(energy))
        changed += np.count_nonzero(by_hessian != best(np.ones_like(energy)))
    print(f"4096 groups. Mismatches vs mean squared activation: {mismatches}. "
          f"Different choices vs uniform weighting: {changed}.")
    assert mismatches == 0

if __name__ == "__main__":
    main()
