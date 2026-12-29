"""Read an eight-byte file two ways. Run with python file.py."""

from struct import unpack

data = bytes.fromhex("A4 61 86 21 00 3C 00 34")


def plane(two_bytes, backwards=False):
    shifts = (6, 4, 2, 0) if backwards else (0, 2, 4, 6)
    result = []
    for byte in two_bytes:
        for shift in shifts:
            code = (byte >> shift) & 3
            if code == 3:
                raise ValueError("Reserved code 3 in a ternary plane")
            result.append(code - 1)
    return result


def read(block, backwards=False):
    if len(block) != 8:
        raise ValueError("This example needs exactly eight bytes")
    first = plane(block[:2], backwards)
    second = plane(block[2:4], backwards)
    # < means low byte first, and each e reads one binary16 value.
    a, b = unpack("<ee", block[4:])
    return [a*t + b*u for t, u in zip(first, second)]


def main():
    for name, backwards in [("Right pair first", False), ("Left pair first", True)]:
        weights = read(data, backwards)
        print(name, weights)
        print(f"Sum {sum(weights):g}, first weight {weights[0]:g}")

    rows, columns, group = 1024, 4096, 128
    groups = rows * (columns // group)
    symbols = rows * columns // 2
    for name, extra in [("Scalar", groups * 4), ("Two planes", groups * 4),
                        ("Pairs", (rows // 8) * 256 * 2 * 2)]:
        print(f"{name:12} {symbols + extra:,} bytes")


if __name__ == "__main__":
    main()
