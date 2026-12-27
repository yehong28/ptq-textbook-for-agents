"""CPU oracles for residual, RoPE and grouped-query rotation placement."""

import numpy as np


def fixture(seed=17):
    """Columns are tokens. Four query readers share two cached value heads."""
    rng = np.random.default_rng(seed)
    R, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    P = rng.uniform(.1, 1., size=(4, 5))
    return dict(R=R, W=rng.normal(size=(4, 6)), gain=np.arange(1., 7.),
                X=rng.normal(size=(6, 5)), V=rng.normal(size=(2, 2, 5)),
                P=P / P.sum(axis=1, keepdims=True),
                O=rng.normal(size=(6, 4, 2)), readers=np.array([0, 0, 1, 1]),
                S=np.array([[[0., -1.], [1., 0.]], [[0., 1.], [-1., 0.]]]))


def rms(X, eps=1e-6):
    return X / np.sqrt(np.mean(X * X, axis=0, keepdims=True) + eps)


def fold_reader(W, gain, R):
    """Reader of the rotated residual after gain-free RMS normalization."""
    return (W * gain[None, :]) @ R.T


def value_output(V, P, O, readers):
    """V[kv,channel,history], P[query,history], O[out,query,channel]."""
    return np.einsum("ohd,hdt,ht->o", O, V[readers], P)


def rotate_values(V, O, S, readers):
    return S @ V, np.einsum("ohd,hjd->ohj", O, S[readers])


def rope_counterexample():
    """Return dense, rotation after position, and rotation before position."""
    q, k = np.eye(2)
    S = np.diag([1., -1.])

    def scores(P):
        return (q @ (P @ k), (S @ q) @ (S @ (P @ k)),
                (S @ q) @ (P @ (S @ k)))

    return np.array([scores(np.eye(2)), scores(np.array([[0., -1.], [1., 0.]]))])


def cayley(R, G, step):
    """Explicit reference solve with signed descent for positive step."""
    A = (G @ R.T - R @ G.T) / 2
    I = np.eye(len(R))
    return np.linalg.solve(I + step * A / 2, (I - step * A / 2) @ R)


def main():
    d = fixture()
    R, W, g, X = [d[name] for name in ("R", "W", "gain", "X")]
    reference = W @ (g[:, None] * rms(X))
    rotated = rms(R @ X)
    transformed = fold_reader(W, g, R)
    np.testing.assert_allclose(transformed @ rotated, reference, atol=1e-12)
    wrong_gain = np.linalg.norm((W @ R.T) @ (g[:, None] * rotated) - reference)
    assert wrong_gain > .1

    H = X @ X.T / X.shape[1]
    Z = R @ X
    np.testing.assert_allclose(Z @ Z.T / X.shape[1], R @ H @ R.T, atol=1e-12)
    assert np.linalg.norm(H - R @ H @ R.T) > .1
    print(f"unmoved gain error {wrong_gain:.6f}")

    V, P, O, S, ids = [d[n] for n in ("V", "P", "O", "S", "readers")]
    original = value_output(V, P, O, ids)
    Vp, Op = rotate_values(V, O, S, ids)
    np.testing.assert_allclose(value_output(Vp, P, Op, ids), original, atol=1e-12)
    broken = Op.copy()
    broken[:, 1] = O[:, 1]
    missing = np.linalg.norm(value_output(Vp, P, broken, ids) - original)
    assert missing > .1
    print(f"one missing reader error {missing:.6f}")

    result = rope_counterexample()
    np.testing.assert_array_equal(result, [[0., 0., 0.], [-1., -1., 1.]])
    print("equal and separated positions (reference, post, pre)", result.tolist())

    G = np.arange(R.size, dtype=float).reshape(R.shape) / R.size
    A = (G @ R.T - R @ G.T) / 2
    eps = 1e-6
    plus, minus = cayley(R, G, eps), cayley(R, G, -eps)
    np.testing.assert_allclose(plus.T @ plus, np.eye(len(R)), atol=1e-12)
    np.testing.assert_allclose(minus.T @ minus, np.eye(len(R)), atol=1e-12)
    slope = np.sum((plus - minus) * G) / (2 * eps)
    np.testing.assert_allclose(slope, -np.sum(A**2), atol=1e-8)
    assert np.sum((minus - R) * G) > 0
    print(f"Cayley slope {slope:.6f}, reversed sign {-slope:.6f}")


if __name__ == "__main__":
    main()
