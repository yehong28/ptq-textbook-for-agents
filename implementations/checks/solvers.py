"""Arithmetic checks for OBC, MagR, QuIP and FlatQuant.

These tiny, synthetic examples isolate the mathematics in the walkthroughs.
They use Python scalars and do not import upstream code, run GPU kernels,
train a model or verify a checkpoint, a benchmark or a runtime defect.
"""

from math import copysign, floor, isclose


def close(value, expected):
    if not isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"got {value}, expected {expected}")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def row_times(row, matrix):
    return tuple(dot(row, column) for column in zip(*matrix))


def quadratic(row, matrix):
    return dot(row_times(row, matrix), row)


def check_obc():
    h = ((2, 1), (1, 2))
    inv = ((2 / 3, -1 / 3), (-1 / 3, 2 / 3))
    w = (0.20, 0.45)

    def choose(row):
        # Fix a unit grid with endpoints -2 and 1.
        costs = [(x - max(-2, min(1, round(x)))) ** 2 for x in row]
        j = min(range(2), key=lambda i: costs[i] / inv[i][i])
        if row[j] != 0 and max(costs) > 0.25:
            j = costs.index(max(costs))
        return j

    close(choose(w), 0)
    close(choose((0.20, 1.60)), 1)
    close(choose((0.20, 1.50)), 0)
    first_error = w[0] - round(w[0])
    remaining = w[1] - first_error * inv[0][1] / inv[0][0]
    free_inverse = inv[1][1] - inv[0][1] ** 2 / inv[0][0]
    close(remaining, 0.55)
    close(free_inverse, 1 / h[1][1])
    second_error = remaining - round(remaining)
    predicted = (first_error**2 / inv[0][0] + second_error**2 / free_inverse) / 2
    stale = (first_error**2 / inv[0][0] + second_error**2 / inv[1][1]) / 2
    actual = quadratic((first_error, w[1] - round(remaining)), h) / 2
    nearest = quadratic(tuple(x - round(x) for x in w), h) / 2
    close(actual, 0.2325)
    close(nearest, 0.3325)
    close(stale, 0.181875)
    close(predicted, actual)
    print(f"OBC    loss {actual:.4f}, nearest {nearest:.4f}, stale inverse {stale:.6f}")


def cap_row(row, alpha):
    """Subtract the L1 projection by solving for the cap via bisection."""
    if sum(abs(x) for x in row) <= alpha:
        return tuple(0.0 for x in row)
    low, high = 0.0, max(map(abs, row))
    for _ in range(80):
        mid = (low + high) / 2
        if sum(max(0, abs(x) - mid) for x in row) > alpha:
            low = mid
        else:
            high = mid
    return tuple(copysign(min(abs(x), high), x) for x in row)


def check_magr():
    for got, expected in zip(cap_row((2, -1.8, 0.2), 0.5), (1.65, -1.65, 0.2)):
        close(got, expected)

    def fit(windows):
        gram = tuple(tuple(sum(t[i] * t[j] for t in windows) for j in range(2))
                     for i in range(2))
        # With one token in the last window, the normalized Gram is
        # outer(x, x) / dot(x, x). Both sequences have total Gram I.
        x = windows[-1]
        target = (2, 1)
        w = target
        for _ in range(2):
            delta = (dot(w, x) - dot(target, x)) / dot(x, x)
            w = cap_row(tuple(v - delta * t for v, t in zip(w, x)), 0.25)
        return gram, w

    a, b = (1, 0), (0, 1)
    g1, last_a = fit([b, a])
    g2, last_b = fit([a, b])
    if g1 != g2 or g1 != (a, b):
        raise AssertionError("total Grams differ or are not identity")
    close(last_a[0], 1.75)
    close(last_b[0], 1.50)
    close(last_a[1], 1)
    close(last_b[1], 1)
    print(f"MagR   same Gram I, first weight with A last {last_a[0]:.2f}, B last {last_b[0]:.2f}")


def check_quip():
    h = ((2, 1), (1, 2))
    w = (1.4, 1.4)
    second = floor(w[1] + 0.5)
    first = floor(w[0] + (w[1] - second) * h[1][0] / h[0][0] + 0.5)
    close(first, 2)
    close(second, 1)
    ldl = quadratic((first - w[0], second - w[1]), h)
    nearest = quadratic(tuple(round(x) - x for x in w), h)
    close(ldl, 0.56)
    close(nearest, 0.96)

    # Rotate both operands first, then deliberately use the wrong metric.
    v = ((0, -1), (1, 0))
    raw = ((4, 0), (0, 1))
    err = (1, 0)
    rotated_err = tuple(dot(err, row) for row in v)
    rotated_h = tuple(tuple(dot(row_times(row, raw), other) for other in v)
                      for row in v)
    matched = quadratic(rotated_err, rotated_h)
    mixed = quadratic(rotated_err, raw)
    close(matched, quadratic(err, raw))
    close(matched, 4)
    close(mixed, 1)
    print(f"QuIP   LDLQ {ldl:.2f}, nearest {nearest:.2f}, matched metric {matched}, mixed {mixed}")


def check_flatquant():
    q, k = (1, 2), (3, -1)
    p = ((2, 1), (0, 1))
    inverse = ((0.5, -0.5), (0, 1))
    key = row_times(k, p)
    paired = dot(row_times(q, tuple(zip(*inverse))), key)
    shared = dot(row_times(q, p), key)
    wrong = dot(row_times(q, inverse), key)
    close(paired, dot(q, k))
    close(paired, 1)
    close(shared, 18)
    close(wrong, 6)
    packed = (-2 & 15) | (3 << 4)
    close(packed, 0x3E)
    for shift, expected in [(0, -2), (4, 3)]:
        nibble = (packed >> shift) & 15
        close(nibble - 16 if nibble >= 8 else nibble, expected)
    print(f"FlatQuant   paired {paired:g}, shared {shared}, plain inverse {wrong:g}, packed 0x{packed:02X}")


if __name__ == "__main__":
    check_obc()
    check_magr()
    check_quip()
    check_flatquant()
