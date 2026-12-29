"""Independent arithmetic for four source traces. No checkpoints, model imports or kernel tests."""
from math import isclose, sqrt


def owq():
    def columns(width, ratio):
        n = round(width * (12 / 13) * (3.01 - 3) / 7 * ratio)
        return n + n % 2

    n = 4096
    k = columns(n, 1)
    assert [k, columns(n, 0.375), columns(11008, 0.375)] == [6, 2, 6]
    nbytes = (n // 32 * 3) * n * 4 + n * 4 + n // 2 + 2 * k * n + k * 4
    assert nbytes == 6359064
    updated = 1.0 - (0.4 - 0) * (-0.5)
    assert isclose(2 * updated, 0.4 + 2.0)
    assert abs(updated - 1.0) > 0.19
    print(f"OWQ        {k} protected columns, {nbytes:,} bytes or {nbytes * 8 / n**2:.5f} bits per weight")


def quarot():
    def rotate(x, y):
        return (x + y) / sqrt(2), (x - y) / sqrt(2)

    dot = sum(a * b for a, b in zip(rotate(3, 1), rotate(1, -2)))
    assert isclose(dot, 1.0)
    packed = (-3 & 15) | (5 << 4)
    assert packed == 0x5D and (packed & 15) - 16 == -3 and packed >> 4 == 5
    nbytes = (128 // 2 + 2 * 2) * 2 * 32 * 32
    assert nbytes == 136 * 1024
    print(f"QuaRot     rotated dot {dot:.3f}, packed byte {packed:#x}, KV payload {nbytes // 1024} KiB/token")


def spinquant():
    # Identity rotation with loss R[0,1], unit row normalization, QR skipped.
    # Internal predictor starts with -G transpose. Five iterations approximate the Cayley map.
    def step(alpha):
        y = [[1., 0.], [-alpha, 1.]]
        for _ in range(5):
            y = [[1 + alpha * y[1][0] / 4, alpha * (1 + y[1][1]) / 4],
                 [-alpha * (1 + y[0][0]) / 4, 1 - alpha * y[0][1] / 4]]
        return y[1][0]  # R[0,1] after transposing back

    slope = (step(1e-5) - step(-1e-5)) / 2e-5
    assert isclose(slope, -0.5)
    assert step(0.1) < 0
    nbytes = (4096**2 + 32 * 128**2) * 4
    assert nbytes == 66 * 1024**2
    print(f"SpinQuant  loss derivative {slope:.5f}, FP32 rotation payload {nbytes // 1024**2} MiB")


def guided():
    def gram(scores):
        rows = [(1, 0), (0, 1)]
        return [[sum(s * x[i] * x[j] for x, s in zip(rows, scores))
                 for j in range(2)] for i in range(2)]

    assert gram([1, 9]) == [[1, 0], [0, 9]]
    assert gram([1, 1]) == [[1, 0], [0, 1]]
    # Same conditional minimizer by direct evaluation of the quadratic.
    def loss(q, rho):
        e = q - 0.45
        return e**2 + (-0.4)**2 + 2 * rho * e * (-0.4)

    assert loss(0, 0) < loss(1, 0) and loss(1, 0.5) < loss(0, 0.5)
    nbytes = 32 * (6 * 4096**2 + 11008**2) * 4 * 4
    assert 1024 * 4096 * 4 * 2 * 7 * 32 == 7 * 1024**3
    assert 2 + 4 * 16 / 4096 == 2.015625
    print(f"GuidedQuant  identity vs diag(1, 9), assignment 0 to 1, FP32 Gram cache {nbytes / 2**30:.4f} GiB")


if __name__ == "__main__":
    owq()
    quarot()
    spinquant()
    guided()
