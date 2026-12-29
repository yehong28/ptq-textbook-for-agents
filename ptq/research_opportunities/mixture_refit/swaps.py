"""Synthetic equal-payload precision swaps on one shared output component.

Each of four experts has a 32-entry direction. Two receive 3-bit codes and
two receive 1-bit codes. This toy uses uniform signed grids, not a BitsMoE
checkpoint or its packing. Run with NumPy and SciPy from any directory.
"""

from itertools import combinations

import numpy as np

from refit import refit


def quantize(w, bits):
    # Symmetric grid with 2**bits levels and no zero. Fit one direction scale.
    m = 2**bits - 1
    v = m * w / np.max(abs(w), axis=1, keepdims=True)
    codes = np.clip(np.rint((v + m) / 2), 0, m)
    q = 2 * codes - m
    return q, np.sum(w * q, axis=1) / np.sum(q * q, axis=1)


def trial(seed):
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(4, 32))
    router = rng.normal(size=(8, 4))
    features = rng.normal(size=(4, 8, 32)) / np.sqrt(8)

    def draw(n):
        latent = rng.normal(size=(n, 8))
        score = latent @ router
        # Select the top two experts, then apply mixing weights to their inputs.
        active = score >= np.sort(score, axis=1)[:, -2:-1]
        mass = np.exp(score - score.max(axis=1, keepdims=True)) * active
        x = np.einsum("td,edi->tei", latent, features) + rng.normal(size=(n, 4, 32)) * 0.3
        return x * (mass / mass.sum(axis=1, keepdims=True))[:, :, None]

    fit_x, select_x, test_x = draw(256), draw(256), draw(1024)
    teacher = np.einsum("tei,ei->te", fit_x, weights)
    actions = list(combinations(range(4), 2))
    scores = []
    for pair in actions:
        b = np.where(np.isin(np.arange(4), pair), 3, 1)[:, None]
        assert b.sum() * 32 == 256
        q, start = quantize(weights, b)
        z = np.einsum("tei,ei->te", fit_x, q)
        ridge = 0.01 * np.sum(z * z) / 4
        single = (np.sum(z * teacher, axis=0) + ridge * start) / (np.sum(z*z, axis=0) + ridge)
        joint = refit(z[:, :, None], np.ones((1, 1)), start[:, None],
                      teacher.sum(axis=1, keepdims=True), ridge)[:, 0]

        def loss(x, a):
            delta = weights - q * a.astype(np.float16).astype(float)[:, None]
            return np.mean(np.einsum("tei,ei->t", x, delta) ** 2)

        scores.append([loss(select_x, a) for a in (start, single, joint)] +
                      [loss(test_x, joint)])

    # Every selected assignment receives the same joint refit at deployment.
    scores = np.asarray(scores)
    picks = scores[:, :3].argmin(axis=0)
    return picks, scores[picks, 3]


if __name__ == "__main__":
    choices, losses = map(np.stack, zip(*(trial(i) for i in range(64))))
    print("Synthetic only. 64 seeds, six equal-payload assignments per seed.")
    for i, name in enumerate(("original scales", "independent refit", "joint refit")):
        print(f"Rank by {name}: mean test MSE {losses[:, i].mean():.4f}, "
              f"{np.sum(choices[:, i] != choices[:, 2])} choices differ from joint.")
