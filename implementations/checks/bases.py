"""Verify scalar controls from four source traces, using only the standard library.

The examples isolate dense equivalence, a merge heuristic and an energy split.
They use synthetic numbers in Python arithmetic. They do not execute repository
code, emulate GPU precision, fit quantizers or measure model performance.
"""

from math import fsum, isclose, sqrt


def check(label, actual, expected):
    if not isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def dot(x, w):
    if len(x) != len(w):
        raise ValueError("different vector widths")
    return fsum(a * b for a, b in zip(x, w))


def check_osplus():
    inputs = [(6, -4), (10, 4)]
    w, bias = (2, -1), 3
    columns = list(zip(*inputs))
    midpoint = [(min(c) + max(c)) / 2 for c in columns]
    radii = [(max(c) - min(c)) / 2 for c in columns]
    new_bias = bias + dot(midpoint, w)
    check("corrected bias", new_bias, 19)
    for threshold in (2, 1):
        scales = [max(1, r / threshold) for r in radii]
        folded = [a * s for a, s in zip(w, scales)]
        wrong_bias = bias + dot(midpoint, folded)
        for x in inputs:
            shifted = [(a - z) / s for a, z, s in zip(x, midpoint, scales)]
            target = dot(x, w) + bias
            check("folded projection", dot(shifted, folded) + new_bias, target)
            check("bias after scaling", dot(shifted, folded) + wrong_bias - target,
                  16 if threshold == 1 else 0)
    print(f"Outlier_Suppression_Plus  bias {new_bias:g}, wrong bias {wrong_bias:g}, "
          f"offset {wrong_bias - new_bias:g}")


def check_qllm():
    peak, copies, coefficient = 12, 3, -2
    parts = [peak / copies] * copies
    check("exact split", dot(parts, [coefficient] * copies), peak * coefficient)
    a, b, u = 3, 1, 2
    scores, errors = [], []
    for v in (-2, 2):
        exact = dot((a, b), (u, v))
        merged = (a + b) * (u + v) / 2
        check("merge residual", exact - merged, (a - b) * (u - v) / 2)
        scores.append((a - b) ** 2 * (u + v) ** 2)
        errors.append((exact - merged) ** 2)
    check("score for opposing weights", scores[0], 0)
    check("score for equal weights", scores[1], 64)
    check("error for opposing weights", errors[0], 16)
    check("error for equal weights", errors[1], 0)
    print(f"QLLM  split product {peak * coefficient}, pair scores {scores}, "
          f"squared errors {errors}")


def check_resq():
    tokens = [(4, 1), (4, -1)]
    columns = list(zip(*tokens))
    n = len(tokens)
    moment = [dot(c, c) / n for c in columns]
    centered = [m - (fsum(c) / n) ** 2 for m, c in zip(moment, columns)]
    check("off-diagonal moment", dot(*columns), 0)
    damp = 0.01 * fsum(moment) / len(moment)
    check("identity shift", damp, 0.085)
    top = max(range(len(moment)), key=lambda j: moment[j] + damp)
    alt = max(range(len(centered)), key=centered.__getitem__)
    check("uncentered protected coordinate", top, 0)
    check("centered protected coordinate", alt, 1)
    share = moment[top] / fsum(moment)
    check("protected energy", share, 16 / 17)
    w = (2, 5)
    for j in (top, alt):
        other = 1 - j
        check("paired products", tokens[0][j] * w[j] + tokens[0][other] * w[other], 13)
    check("nominal bytes per mixed head", (56 * 4 + 8 * 8) / 8, 36)
    print(f"project-resq  moment {moment}, centered {centered}, protected {share:.6f}")


def check_smoothrot():
    def mix(pair):
        a, b = pair
        return ((a + b) / sqrt(2), (a - b) / sqrt(2))

    column = (-4, 1)
    signed = sqrt(16 / max(column))
    absolute = sqrt(16 / max(map(abs, column)))
    check("signed maximum", signed, 4)
    check("absolute maximum", absolute, 2)
    x, w = (16, 2), (-4, 1)
    target = dot(x, w)
    for s in (signed, absolute):
        activation = mix((x[0] / s, x[1]))
        weight = mix((w[0] * s, w[1]))
        check("correct order", dot(activation, weight), target)
    a, b = mix(x)
    reversed_order = dot((a / signed, b), mix((w[0] * signed, w[1])))
    check("one-sided reversal", reversed_order, -152.75)
    print(f"smoothrot  signed/absolute scales {signed:g}/{absolute:g}, "
          f"correct {target:g}, reversed {reversed_order:g}")


if __name__ == "__main__":
    check_osplus()
    check_qllm()
    check_resq()
    check_smoothrot()
