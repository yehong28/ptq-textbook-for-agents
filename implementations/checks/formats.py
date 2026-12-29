"""Synthetic, CPU-only arithmetic for four PTQ implementation traces.

No clone, tensor files or third-party code are loaded. These checks isolate
scale, bias, bit-count and dispatch assumptions in exact or scalar arithmetic.
They cannot reproduce training data, hardware rounding, solver outcomes,
model quality, latency, or the provenance of any fitted coefficient table.
"""

from math import floor, isclose, log2


def close(actual, expected):
    if not isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
        raise AssertionError(f"got {actual!r}, expected {expected!r}")


def check_quik():
    x, w, fp = [2, 17], [1, -0.5], 3
    t = 0.5
    a = min(x)
    s = max((max(x) - a) / 15, 1e-6)
    k = [round((v - a) / s) - 8 for v in x]
    c = [round(v / t) for v in w]
    product = s * t * sum(i * j for i, j in zip(k, c))
    offset = (a + 8 * s) * sum(w)
    mixed = product + offset + fp
    direct = sum(v * u for v, u in zip(x, w)) + fp
    # The simulator includes zero in its range even for positive-only x.
    sim_step = max(x) / 15
    simulated = sum(sim_step * round(v / sim_step) * u for v, u in zip(x, w)) + fp
    close(product, -11.5)
    close(offset, 5)
    close(mixed, -3.5)
    close(mixed, direct)
    close(simulated, -97 / 30)
    close((4096 - 256) * 4 / 4096 + 256 * 16 / 4096, 4.75)
    for peak, expected in [(6, 1.2), (24, 1.6)]:
        step = peak / 15
        close(round(1.125 / step) * step, expected)
    print(f"QUIK       ordinary offset {offset:g}, mixed {mixed:g}, simulation {simulated:.6f}")


def check_llm_fp4():
    # E2M1. Effective channel biases share a fractional part.
    maxima = [6, 0.1875]
    raw = [3 + log2(1.5 / a) for a in maxima]
    t = min(raw)
    shifted = [t + min(3, max(0, round(b) - round(t))) for b in raw]

    def decode(x, b):
        x = min(x, 1.5 * 2 ** (3 - b))
        step = 2 ** (max(1, floor(log2(x) + b)) - 1 - b)
        return step * round(x / step)

    for got, expected in zip(raw + shifted, [1, 6, 1, 4]):
        close(got, expected)
    out = [decode(0.09, b) for b in shifted]
    close(out[0], 0)
    close(out[1], 0.0625)
    close(decode(0.09, raw[1]), 0.09375)
    close(decode(1.125, 1), 1)
    close(0.01 + 99 * (1.2 - 0.01) / 100, 1.1881)
    print(f"LLM-FP4    shifted {out}, unconstrained second channel {decode(0.09, raw[1]):g}")


def check_fp_quant():
    grid = [0, 0.5, 1, 1.5, 2, 3, 4, 6]

    def nearest_even(x):
        index = min(range(8), key=lambda i: (abs(grid[i] - x), i % 2))
        return grid[index]

    peak = 9
    mx_stored = 2 ** floor(log2(peak))
    mx_effective = mx_stored / 3
    nv_global = 448 * 6 / peak
    # This example has a single global maximum, so E4M3 encodes 448 exactly.
    nv_stored = nv_global * peak / 6
    nv_effective = nv_stored / nv_global
    mx = mx_effective * nearest_even(peak / mx_effective)
    nv = nv_effective * nearest_even(peak / nv_effective)
    close(mx_stored, 8)
    close(nv_stored, 448)
    close(mx, 8)
    close(nv, 9)
    # Strict greater-than threshold comparisons send ties to the lower value.
    tie = 0.75
    lower = grid[sum(tie > (a + b) / 2 for a, b in zip(grid, grid[1:]))]
    close(nearest_even(tie), 1)
    close(lower, 0.5)
    # Keep the first 16-wide block fixed at peak 6, vary its neighbor.
    for second_peak, expected in [(6, 4 / 3), (24, 0)]:
        scale = 2 ** floor(log2(max(6, second_peak))) / 3
        close(scale * nearest_even(1.125 / scale), expected)
        global_gain = 448 * 6 / second_peak
        if global_gain not in (448, 112):
            raise AssertionError("unexpected E4M3 scale")
        close(nearest_even(1.125), 1)
    print(f"FP-Quant   peak 9 maps to MX {mx:g}, NV {nv:g}, midpoint {nearest_even(tie):g} vs {lower:g}")


def check_q_palette():
    per_tile = [16 * 16 // 2 * width // 16 for width in (6, 7)]
    close(per_tile[0], 48)
    close(per_tile[1], 56)
    n = 4096**2
    tiles_per_half = n // 2 // 256
    payload = sum(per_tile) * tiles_per_half * 2
    table = (1 << 9) * 2 * 2
    rate = (payload + table) * 8 / n
    close(payload, 6815744)
    close(rate, 3.2509765625)

    # Artificial millisecond coefficients for the two optional backends.
    # A string split yields "1". Comparing to integer 1 charges False.
    _, _, flag = "q_15_1".split("_")
    costs = {False: 0.2, True: 0.4}
    charged = 4.7 + costs[flag == 1]
    requested = 4.7 + costs[flag == "1"]
    close(charged, 4.9)
    close(requested, 5.1)
    if not charged < 1000 / 200 < requested:
        raise AssertionError("expected opposite sides of the synthetic budget")
    print(f"Q-Palette  {rate} bits/weight, synthetic latency {charged:.1f} vs {requested:.1f} ms")


if __name__ == "__main__":
    check_quik()
    check_llm_fp4()
    check_fp_quant()
    check_q_palette()
