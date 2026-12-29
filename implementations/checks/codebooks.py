"""Small independent arithmetic checks for four quantization walkthroughs.

Uses synthetic numbers and the Python standard library. Checks mathematical
identities and selected format assumptions only. It never imports cloned
repositories, instantiates a model, runs CUDA, or measures speed or accuracy.
The SpQR example is conditional on the stated grid and sparse value.
"""

from math import ceil, isclose
from struct import pack, unpack


def close(actual, expected):
    if not isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
        raise AssertionError(f"got {actual!r}, expected {expected!r}")


def check_aqlm():
    # Geometry of a 4096 x 4096 projection. The converter stores signed
    # integer indices with separate FP16 books and row scales.
    d = 4096
    count = d * d // 8
    costs = []
    for books, bits in [(1, 16), (2, 8)]:
        code_bytes = count * books * (bits // 8)
        table_bytes = books * (1 << bits) * 8 * 2
        costs.append(8 * (code_bytes + table_bytes + 2 * d) / d**2)
    close(costs[0], 2.50390625)
    close(costs[1], 2.0078125)
    for index in (0, 1, 32767, 32768, 65535):
        signed = index if index < 32768 else index - 65536
        close(unpack("<H", pack("<h", signed))[0], index)
        close(signed % 65536, index)

    # Correlated activations can favor the larger weight-space error.
    x = [(1, 1), (2, 2), (2, 1)]
    gram = [[sum(t[i] * t[j] for t in x) / len(x) for j in range(2)]
            for i in range(2)]
    for delta, expected in [((1, -1), 1 / 3), ((0, 1), 2)]:
        direct = sum((a * delta[0] + b * delta[1]) ** 2 for a, b in x) / len(x)
        via_gram = sum(delta[i] * gram[i][j] * delta[j]
                       for i in range(2) for j in range(2))
        close(via_gram, direct)
        close(direct, expected)
    print(f"AQLM: 1x16 {costs[0]} and 2x8 {costs[1]} bits/weight, signed indices and Gram loss agree")


def check_vptq():
    # Pack the inner group as one little-endian bit stream, then decode
    # individual vectors from pairs of adjacent 32-bit words.
    indices = [1, 65535, 0x1234, 0x8001]
    close(indices[0] | (indices[1] << 16), 0xFFFF0001)
    residual = [0x12, 0x34, 0x56, 0x78]
    stream = sum((i | r << 16) << (24 * j)
                 for j, (i, r) in enumerate(zip(indices, residual)))
    words = [(stream >> (32 * j)) & 0xFFFFFFFF for j in range(3)]
    close(words[0], 0xFF120001)
    for j in range(4):
        k, shift = divmod(24 * j, 32)
        pair = words[k] | ((words + [0])[k + 1] << 32)
        close((pair >> shift) & 65535, indices[j])
        close((pair >> (shift + 16)) & 255, residual[j])

    # Packed columns are in permutation order, affine terms in input order.
    permutation = [2, 0, 1]
    columns = [(2, 1), (1, -1), (-2, 4)]
    scales, offsets, x = [2, 0.5, 3], [1, 2, -1], [4, 5, 6]
    for row, expected in enumerate((47, 28)):
        dense = [columns[permutation.index(j)][row] * scales[j] + offsets[j]
                 for j in range(3)]
        reference = sum(value * activation for value, activation in zip(dense, x))
        fused = sum(columns[k][row] * (x[j] * scales[j]) + x[j] * offsets[j]
                    for k, j in enumerate(permutation))
        close(reference, expected)
        close(fused, reference)
    print("VPTQ: 0xFFFF0001, 24-bit fields across words, and permutation with column scales agree")


def check_spqr():
    # Illustrate first-stage leave-one-out with identity curvature,
    # no rounding of the zero point and no second-stage metadata rounding.
    def error(values):
        low, high = min(values), max(values)
        step = (high - low) / 7
        return sum((w - (low + step * round((w - low) / step))) ** 2
                   for w in values)

    row = [-1, -0.5, 0, 0.5, 1, 6]
    gain = error(row) - error(row[:-1])
    close(gain, 0.5 - 3 / 98)
    # The upper endpoint itself has no rounding error before removal.
    close(-1 + round((row[-1] + 1) / 1) * 1, row[-1])
    close(4 + 6 / 16 + 64 / 256 + 32 * 0.002, 4.689)
    close(64 / 16, 4)

    step, zero, exception = 0.25, 3.2, 2.0
    placeholder = step * (round(zero) - zero)
    close(placeholder, -0.05)
    close(placeholder + exception, 1.95)
    close(placeholder + (exception - placeholder), 2.0)
    print(f"SpQR: endpoint removal saves {gain:.6f} squared error, overwrite 2.00 vs unadjusted addition 1.95")


def check_squeezellm():
    # Weight sensitivity uses a strict inequality at the kth value.
    scores = [12, 11, 11, 4, 1]
    cutoff = sorted(scores, reverse=True)[3 - 1]
    close(sum(score > cutoff for score in scores), 1)
    close(int(4096**2 * 0.05 / 100) - 1, 8387)
    # Reconstruct the two special three-bit labels at word boundaries.
    for offset in range(8):
        labels = [(3 * j + offset) % 8 for j in range(32)]
        packed = sum(label << (3 * j) for j, label in enumerate(labels))
        lo, mid, hi = unpack("<III", packed.to_bytes(12, "little"))
        close((lo >> 30) | ((mid & 1) << 2), labels[10])
        close((mid >> 31) | ((hi & 3) << 1), labels[21])
    centroids = [-0.4, -0.03, 0.12, 0.8]
    placeholder = min(centroids, key=abs)
    residual = 1.2 - placeholder
    close(residual, 1.23)
    close(placeholder * 2 + residual * 2, 2.4)
    d = 4096
    bits = 4 + (32 * d * 16 + 32 * (d + 1) + 64 * ceil(0.0045 * d**2)) / d**2
    close(round(bits, 2), 4.42)
    print(f"SqueezeLLM: strict cutoff, split labels 10 and 21, zero correction and {bits:.2f} bits/weight agree")


if __name__ == "__main__":
    check_aqlm()
    check_vptq()
    check_spqr()
    check_squeezellm()
