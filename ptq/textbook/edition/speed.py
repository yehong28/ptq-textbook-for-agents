"""A paper machine. Its times are predictions in microseconds, not benchmarks."""

inputs, outputs = 4096, 1024
original = 8_388_608
packed = 2_228_224
bandwidth = 1_000_000       # bytes per microsecond
arithmetic = 200_000_000    # operations per microsecond

row_bytes = 2 * (inputs + outputs)
row_ops = 2 * inputs * outputs


def times(rows, weight_bytes, rate):
    move = (weight_bytes + rows * row_bytes) / bandwidth
    compute = rows * row_ops / rate
    return move, compute


def crossing(weight_bytes, rate):
    # Time per extra row has to be greater for computation than for traffic.
    difference = row_ops / rate - row_bytes / bandwidth
    if difference <= 0:
        return float("inf")
    return (weight_bytes / bandwidth) / difference


def main():
    packed_rate = arithmetic       # try dividing just this rate by two
    for name, size, rate in [("Original", original, arithmetic),
                             ("Packed", packed, packed_rate)]:
        print(f"{name} crosses at {crossing(size, rate):.2f} rows")
    print(" Rows   Original      Packed    Speedup")
    for m in (1, 64, 128, 256, 512):
        before = max(times(m, original, arithmetic))
        after = max(times(m, packed, packed_rate))
        print(f"{m:5} {before:10.3f} {after:11.3f} {before/after:9.2f}x")


if __name__ == "__main__":
    main()
