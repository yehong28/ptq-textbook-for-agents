"""Synthetic key-cache experiment with controlled page order.

Run with Python 3 and NumPy using "python systems_pilot.py".
No model weights, accelerator, downloads or precomputed results are used.
"""
import numpy as np
from numpy.testing import assert_allclose


D = 16
WIDTH = D // 2
PAGE = 32
PAGES = 16
SEEDS = 32
QMAX = 3   # Symmetric three-bit codes with one unused bit pattern.


def attention(q, k, v):
    """A final read with every cached position visible to every probe."""
    scores = q @ k.reshape(-1, D).T / np.sqrt(D)
    a = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (a / a.sum(axis=1, keepdims=True)) @ v.reshape(-1, D)


def choose(keys):
    """One bit selects the half with higher total squared magnitude."""
    u = keys.reshape(len(keys), -1, 2, WIDTH)
    return np.sum(u * u, axis=(1, 3)).argmax(axis=1)


def evaluate(q, keys, values, tags, tables, fixed):
    y = attention(q, keys, values)
    first = choose(keys[:, :1])
    previous = np.r_[first[0], choose(keys[:-1])]
    choices = {"previous": previous, "first": first, "oracle": tags}
    runs = {"fixed": np.broadcast_to(fixed, (PAGES, D))}
    runs.update({name: tables[idx] for name, idx in choices.items()})
    error = {}
    for name, scales in runs.items():
        s = scales[:, None, :]
        code = np.rint(keys / s).clip(-QMAX, QMAX)
        y_hat = attention(q, s * code, values)
        error[name] = np.sum((y - y_hat) ** 2) / np.sum(y ** 2)
    misses = {k: np.sum(idx != tags) for k, idx in choices.items()}
    return y, error, misses


def trial(seed, ratio):
    rng = np.random.default_rng(seed)
    # Calibration pages share the same standardized draws across regimes.
    cal = rng.standard_normal((64, PAGE, D))
    peak = np.abs(cal).max(axis=1).mean(axis=0)
    shape = np.r_[np.full(WIDTH, ratio), np.ones(WIDTH)]
    shape /= np.sqrt(np.mean(shape ** 2))
    profiles = np.stack([shape, shape[::-1]])

    def store(step):
        return step.astype(np.float16).astype(np.float64)

    steps = profiles * peak / QMAX
    tables = store(steps)
    fixed = store(steps.mean(axis=0))

    tags = np.repeat([0, 1], PAGES // 2)
    k = rng.standard_normal((PAGES, PAGE, D)) * profiles[tags, None, :]
    v = rng.standard_normal(k.shape)
    q = rng.standard_normal((64, D))
    # Regroup the very same K/V pairs, keeping positions within pages.
    order = np.arange(PAGES).reshape(2, -1).T.reshape(-1)
    y, blocked, bad_b = evaluate(q, k, v, tags, tables, fixed)
    z, mixed, bad_m = evaluate(q, k[order], v[order], tags[order],
                               tables, fixed)
    assert_allclose(y, z, atol=1e-12, rtol=0)
    for name in ("fixed", "first", "oracle"):
        assert_allclose(blocked[name], mixed[name], atol=1e-12, rtol=0)
    if ratio == 1:
        # Identical regimes make every policy numerically equivalent.
        for results in (blocked, mixed):
            assert_allclose(list(results.values()), results["fixed"])
    return blocked, mixed, bad_b, bad_m


def main():
    trial(0, 1)
    samples = [trial(seed, 2) for seed in range(SEEDS)]
    print("Mean squared output error / reference energy (%)")
    print("rule       blocked  alternating   mean selector misses / 16")
    for name in ("fixed", "previous", "first", "oracle"):
        a, b = [100 * np.mean([x[j][name] for x in samples])
                for j in (0, 1)]
        misses = ""
        if name != "fixed":
            u, v = [np.mean([x[j][name] for x in samples])
                    for j in (2, 3)]
            misses = f"{u:6.2f} / {v:.2f}"
        print(f"{name:9} {a:8.3f} {b:11.3f}          {misses}")

    def wins(j, a, b):
        return sum(x[j][a] < x[j][b] for x in samples)

    for j, order in enumerate(("blocked", "alternating")):
        for a, b in (("previous", "fixed"), ("first", "previous")):
            print(f"{order}: {a} beats {b} in {wins(j, a, b)}/{SEEDS}")
    # The reported ordering is an empirical result for these fixed draws.
    assert wins(0, "previous", "fixed") == 28
    assert wins(1, "previous", "fixed") == 0
    assert wins(1, "first", "previous") == SEEDS


if __name__ == "__main__":
    main()
