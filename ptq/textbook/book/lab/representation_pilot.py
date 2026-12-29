"""Can one-bit refitting anticipate its own feedback?

Run with Python 3 and NumPy. All observations are synthetic. The same
rows are reused at every correlation strength. Each proposal has one
replay, followed by an accept/reject decision against the first pass.
"""

import numpy as np
from numpy.testing import assert_allclose


WIDTH = 16
SEEDS = 8
ROWS_PER_SEED = 512
TOL = 1e-11


def moment(rho, width):
    """Stationary AR(1) second moment and conditional pivots."""
    assert 0 <= rho < 1
    j = np.arange(width)
    H = rho ** np.abs(j[:, None] - j)
    pivots = np.full(width, 1.0 - rho**2)
    pivots[-1] = 1.0
    return H, pivots


def mean_magnitude(values, pivots):
    return (np.abs(values) * pivots).sum(axis=1) / pivots.sum()


def bilinear(a, H, b):
    return np.einsum("ni,ij,nj->n", a, H, b, optimize=False)


def replay(W, s, rho, H, pivots):
    """Greedy encoding with exact forward error feedback."""
    v = np.empty_like(W)
    codes = np.empty_like(W)
    carry = np.zeros(len(W))
    for j in range(W.shape[1]):
        v[:, j] = W[:, j] + rho * carry
        codes[:, j] = np.where(v[:, j] < 0.0, -1.0, 1.0)
        carry = v[:, j] - s * codes[:, j]

    E = W - s[:, None] * codes
    loss = bilinear(E, H, E)
    trajectory = ((v - s[:, None] * codes) ** 2 * pivots).sum(axis=1)
    assert_allclose(loss, trajectory, atol=TOL, rtol=TOL)
    return v, codes, loss


def experiment(W, rho):
    H, pivots = moment(rho, W.shape[1])
    s = mean_magnitude(W, pivots)
    v, c, base = replay(W, s, rho, H, pivots)
    saved = mean_magnitude(v, pivots)
    optimum = np.maximum(0, bilinear(c, H, W) / bilinear(c, H, c))
    saved_score = ((v - saved[:, None] * c) ** 2 * pivots).sum(axis=1)
    assert np.all(saved_score <= base + TOL)
    if rho == 0:
        assert_allclose(saved, s)
        assert_allclose(optimum, s)

    results = []
    for name, proposal in [("saved", saved), ("fixed", optimum)]:
        E = W - proposal[:, None] * c
        frozen = bilinear(E, H, E)
        _, codes, loss = replay(W, proposal, rho, H, pivots)
        changed = (codes != c).any(axis=1)
        same = ~changed
        assert_allclose(loss[same], frozen[same], atol=TOL)
        worse = loss > base + TOL
        if name == "fixed":
            assert np.all(frozen <= base + TOL)
            assert not np.any(worse & same)
        if rho == 0:
            assert not np.any(changed | worse)
            assert_allclose(loss, base, atol=TOL)
        kept = np.minimum(loss, base)
        gain = 100 * (base.sum() - kept.sum()) / base.sum()
        results.append((name, changed, worse, gain, base, kept))
    return results


def main():
    W = np.vstack([
        np.random.default_rng(seed).standard_normal(
            (ROWS_PER_SEED, WIDTH)
        )
        for seed in range(SEEDS)
    ])
    print(f"{len(W)} synthetic rows of width {WIDTH}")
    print("rho   fit   changed  worse  worse_same  gain%  seed_gain_range%")
    for rho in (0.0, 0.5, 0.9):
        paired = []
        for name, changed, worse, gain, base, kept in experiment(W, rho):
            sums = base.reshape(SEEDS, ROWS_PER_SEED).sum(axis=1)
            after = kept.reshape(SEEDS, ROWS_PER_SEED).sum(axis=1)
            by_seed = 100 * (sums - after) / sums
            print(f"{rho:.1f}  {name:>5}  {changed.sum():7d}  "
                  f"{worse.sum():5d}  {(worse & ~changed).sum():10d}  "
                  f"{gain:5.2f}  {by_seed.min():.2f}..{by_seed.max():.2f}")
            switched_gain = (base[changed] - kept[changed]).sum()
            print(f"     gain from switched rows, percentage points "
                  f"{100 * switched_gain / base.sum():.2f}")
            paired.append(by_seed)
        diff = paired[0] - paired[1]
        print(f"     paired seed advantage for saved, percentage "
              f"points {diff.min():.2f}..{diff.max():.2f}")


if __name__ == "__main__":
    main()
