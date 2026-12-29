"""Reproduce the examples in Block reconstruction and error propagation.

Run with Python 3 and NumPy, e.g. python examples/reconstruction.py.
Tokens are columns. Tables show sums of squared errors, not token means.
"""

import numpy as np


def energy(a):
    return float(np.sum(a * a))


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


def paired_moments(W, paired_batches):
    """Sufficient statistics for mean squared teacher error per token."""
    m, d = W.shape
    gram = np.zeros((d, d), dtype=np.float64)
    cross = np.zeros((m, d), dtype=np.float64)
    base = count = 0
    for X, Z in paired_batches:
        R = W @ (X - Z)
        gram += Z @ Z.T
        cross += R @ Z.T
        base += np.sum(R * R)
        count += Z.shape[1]
    return gram / count, cross / count, base / count


def solve_row(y, Z, initial, levels=(1, 2)):
    """Direct coordinate selection followed by exact free-coordinate refits.

    Use the original target throughout. The first listed level wins a tie.
    """
    v = np.array(initial, dtype=float)
    proposals = []
    for j, z in enumerate(Z):
        residual = y - v @ Z
        proposal = v[j]
        if z @ z:
            proposal += residual @ z / (z @ z)
        proposals.append(proposal)
        v[j] = min(levels, key=lambda q: abs(q - proposal))
        free = Z[j + 1:]
        if free.size:
            target = y - v[:j + 1] @ Z[:j + 1]
            v[j + 1:] = np.linalg.lstsq(free.T, target, rcond=None)[0]
            check((y - v @ Z) @ free.T, 0)
    return np.array(proposals), v


def three_tokens():
    W = np.array([[1.4, 1.3]])
    X = np.array([[2., 0., 1.], [0., 2., 0.]])
    Z = np.array([[1., 0., 1.], [1., 1., 0.]])
    Y = W @ X
    R = Y - W @ Z
    check(R, [[0.1, 1.3, 0.]])
    check(energy(R), 1.70)
    check(np.sum(R * ((W - [[1., 2.]]) @ Z)), -0.94)

    # Split into unequal batches. Every token must have the same weight.
    H, C, b = paired_moments(W, [(X[:, :1], Z[:, :1]), (X[:, 1:], Z[:, 1:])])
    P = np.linalg.pinv(Z) @ Z
    center = W + R @ np.linalg.pinv(Z)
    check(W + C @ np.linalg.pinv(H), center)
    check(center, [[1., 2.2]])
    check(Y - center @ Z, [[-0.4, 0.4, 0.4]])
    floor = energy(R - R @ P)
    check(floor, 0.48)

    rows = [(1, 1), (2, 1), (1, 2), (2, 2)]
    costs = []
    print("Row        Original     Deployed     Asymmetric")
    for row in rows:
        U = np.array([row])
        E = W - U
        scores = [energy(E @ X), energy(E @ Z), energy(Y - U @ Z)]
        print(f"{row}  " + " ".join(f"{v:11.2f}" for v in scores))
        costs.append(scores)
        check(scores[2], floor + energy((center - U) @ Z))
        check(scores[2] / X.shape[1],
              b + 2 * np.sum(E * C) + np.trace(E @ H @ E.T))
    check(costs, [[1.16, 0.74, 3.36], [2.16, 0.54, 2.96],
                  [2.76, 0.74, 0.56], [3.76, 2.54, 2.16]])

    alpha = energy(R @ P) / energy(R)
    check(alpha, 1.22 / 1.70)
    for strength in [0., 1 / 13, alpha, 1.]:
        target = W @ Z + strength * R
        loss = [energy(target - np.array(u) @ Z) for u in rows]
        check(loss[1] - loss[2], -0.20 + 2.60 * strength)
    print(f"Continuous center {center[0]}, floor {floor:.2f}, "
          f"CoreQ strength {alpha:.3f}")

    for lam in (0.1, 1.0):
        metric = H + lam * np.eye(W.shape[1])
        ridge = W + np.linalg.solve(metric, C.T).T

        def objective(U):
            return energy(Y - U @ Z) / Z.shape[1] + lam * energy(U - W)

        for row in rows:
            delta = np.array(row) - ridge
            check(objective(np.array(row)) - objective(ridge),
                  np.trace(delta @ metric @ delta.T))

    proposals, solution = solve_row(Y[0], Z, W[0])
    check(proposals, [1.45, 2.2])
    check(solution, [1., 2.])
    print(f"Sequential proposals {proposals} give {solution}")


def early_commitment():
    Z = np.array([[1., 0.], [1., 1.]])
    y = np.array([3., 2.])
    proposals, solution = solve_row(y, Z, [1.4, 1.3])
    check(proposals, [1.7, 1.5])
    check(energy(y - solution @ Z), 1)
    check(np.linalg.solve(Z.T, y), [1., 2.])


def block_checks():
    # The best intermediate activation need not give the best final output.
    check(2.6 * 20 / 13, 4)
    best = {a: min((4 - a * w)**2 for w in (1, 2)) for a in (2, 3)}
    check([best[2], best[3]], [0, 1])
    errors = np.array([[0.1, 0.], [0., 0.3], [0.1, -0.5]])
    g = np.array([5., 1.])
    check(np.sum((errors * g)**2, axis=1), [0.25, 0.09, 0.50])
    check(errors[2] @ g, 0)

    # Use a finite isotropic noise distribution to check the second moment.
    J = np.array([[2., -3., 0.], [1., 1., 0.4]])
    k = len(J)
    noise = k * np.vstack((np.eye(k), -np.eye(k)))
    gradients = -noise @ J / k
    check(gradients.T @ gradients / len(noise), J.T @ J / k)

    p, a, q, u, y = 0.3, 1.7, 2., -1.2, 0.5
    mean = p * a + (1 - p) * q
    check(p * (y - u * a)**2 + (1 - p) * (y - u * q)**2,
          (y - u * mean)**2 + u**2 * p * (1 - p) * (a - q)**2)
    teacher = np.array([2., 0., -1.])
    student = teacher[::-1]
    check(np.sort(teacher), np.sort(student))
    check(energy(teacher - student), 18)


def truncate(M, rank):
    left, values, right = np.linalg.svd(M, full_matrices=False)
    return (left[:, :rank] * values[:rank]) @ right[:rank]


def rank_repair(D, Z, rank):
    """Minimize ||D - A Z||_F^2 for rank(A) <= rank."""
    inverse = np.linalg.pinv(Z)
    reachable = D @ (inverse @ Z)
    return truncate(reachable, rank) @ inverse


def rank_checks():
    W = np.diag([1.4, 1.])
    U = Z = np.eye(2)
    X = np.diag([1., 2.])
    D = W @ X - U @ Z
    local = truncate(W - U, 1)
    joint = rank_repair(D, Z, 1)
    costs = [energy(D - A @ Z) for A in (local, joint)]
    check(costs, [1., 0.16])
    print(f"Rank-one teacher loss, local fit {costs[0]:.2f}, "
          f"asymmetric fit {costs[1]:.2f}")

    # Two identical input rows make the input moment singular.
    Z = np.array([[1., 1., 0., 0.], [1., 1., 0., 0.], [0., 0., 1., 0.]])
    D = np.array([[3., 1., 0., 5.], [0., 0., 1., 0.]])
    for rank, expected in enumerate([36., 28., 27.]):
        A = rank_repair(D, Z, rank)
        if np.linalg.matrix_rank(A) > rank:
            raise AssertionError("Correction exceeds the rank budget")
        check(energy(D - A @ Z), expected)


if __name__ == "__main__":
    three_tokens()
    early_commitment()
    block_checks()
    rank_checks()
    print("All checks passed.")
