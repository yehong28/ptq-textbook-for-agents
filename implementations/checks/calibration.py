"""Check small examples from four calibration walkthroughs with Python scalars.

All inputs are synthetic. These checks exercise the equations and selected
edge cases, without loading a checkpoint, importing cloned code, emulating
half precision, testing a CUDA kernel or estimating measured model quality.
"""

import math


def check_number(label, value, expected):
    if not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{label} expected {expected}, got {value}")


def dot(left, right):
    if len(left) != len(right):
        raise ValueError("different vector lengths")
    return math.fsum(a * b for a, b in zip(left, right))


def check_gptq():
    # U is a triangular factor of the inverse damped Hessian.
    upper = ((1.0, -0.5), (0.0, 1.0))
    original = (0.4, 0.4)
    work = list(original)
    rounded = []
    loss = 0.0
    for j, row in enumerate(upper):
        code = round(work[j])
        rounded.append(code)
        error = (work[j] - code) / row[j]
        loss += 0.5 * error**2
        for k in range(j, len(row)):
            work[k] -= error * row[k]
        check_number(f"committed column {j}", work[j], code)

    # H = inverse(U.T @ U), calculated independently for this example.
    hessian = ((1.25, 0.5), (0.5, 1.0))

    def quadratic(codes):
        delta = [w - q for w, q in zip(original, codes)]
        return 0.5 * dot(delta, [dot(row, delta) for row in hessian])

    baseline = quadratic([round(w) for w in original])
    check_number("GPTQ second code", rounded[1], 1)
    check_number("sum of normalized errors", loss, 0.16)
    check_number("direct quadratic", quadratic(rounded), loss)
    check_number("nearest quadratic", baseline, 0.26)
    print(f"gptq  codes {rounded}, loss {loss:.2f} versus nearest {baseline:.2f}")


def check_awq():
    means, weights, inputs = (1, 16), (4, 1), (2, 3)
    u = [max(x**0.5, 1e-4) for x in means]
    scales = [x / math.sqrt(max(u) * min(u)) for x in u]
    transformed = [w * s for w, s in zip(weights, scales)]
    adjusted = [x / s for x, s in zip(inputs, scales)]
    check_number("first AWQ scale", scales[0], 0.5)
    check_number("second AWQ scale", scales[1], 2)
    result = dot(transformed, adjusted)
    check_number("folded dot product", result, dot(weights, inputs))
    check_number("AWQ example", result, 11)

    # A one-sided group exposes the difference between clamping the zero
    # point and extending the original extrema to include zero.
    group = (2, 3) * 64
    step = max(max(group) - min(group), 1e-5) / 15
    zero = min(15, max(0, -round(min(group) / step)))
    decoded = [
        (min(15, max(0, round(w / step) + zero)) - zero) * step for w in group
    ]
    check_number("one-sided decoded maximum", max(decoded), 1)
    bits = (4096 * 4096 * 4 + 2 * 32 * 4096 * 16) / (4096 * 4096)
    check_number("aligned G128 payload", bits, 4.25)
    print(f"llm-awq  dot {result:g}, one-sided maximum {max(decoded):g}, {bits:g} bits/weight")


def check_smoothquant():
    weights = (1, 4, 0.25)
    shared = math.sqrt(16 / max(abs(w) for w in weights))
    check_number("joint QKV scale", shared, 2)
    folded = [(12 / shared) * (w * shared) for w in weights]
    for value, expected in zip(folded, (12, 48, 3)):
        check_number("folded QKV contribution", value, expected)
    probs = [1 / 512] * 512
    values = [1] * len(probs)
    before = dot(probs, values)
    after = dot([round(127 * probability) / 127 for probability in probs], values)
    check_number("uniform floating PV", before, 1)
    check_number("uniform rounded PV", after, 0)
    print(f"smoothquant  QKV scale {shared:g}, diffuse PV {before:g} to {after:g}")


def check_omniquant():
    def augmented(y):
        return (y - 10) ** 2 + (y - 6) ** 2

    optimum = min(range(13), key=augmented)
    check_number("augmented optimum", optimum, 8)
    check_number("unavoidable loss", augmented(optimum), 8)
    for y in (-3, 0, 7, 8.2, 10, 12):
        check_number("target identity", augmented(y), 2 * (y - 8) ** 2 + 8)

    def rotated_score(scales):
        q = [x / s for x, s in zip((1, 0), scales)]
        k = [x * s for x, s in zip((0, 1), scales)]
        return dot(q, (-k[1], k[0]))

    base, untied, tied = [rotated_score(s) for s in ((1, 1), (2, 1), (2, 2))]
    check_number("unscaled rotary score", base, -1)
    check_number("untied rotary score", untied, -0.5)
    check_number("pair-tied rotary score", tied, base)
    print(f"OmniQuant  augmented optimum {optimum}, rotary scores {base:g}, {untied:g}, {tied:g}")


if __name__ == "__main__":
    check_gptq()
    check_awq()
    check_smoothquant()
    check_omniquant()
