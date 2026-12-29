"""Cache contents after each step and the answer on the boundary step."""

from math import exp

last_score = 0.49


def cache_bytes(tokens, width=32, group=32):
    """One head. Unpacked entries cost 16 bits, packed groups use two 16-bit fields."""
    if width % group or tokens < 0:
        raise ValueError("Use complete value groups and a nonnegative length.")
    keys_waiting = tokens % group
    values_waiting = min(tokens, group)

    def size(waiting):
        groups = (tokens - waiting) * width // group
        return waiting * width * 2 + groups * (2 * group + 32) // 8

    return size(keys_waiting), size(values_waiting)


def attention(scores, values):
    maximum = max(scores)
    masses = [exp(s - maximum) for s in scores]
    return sum(m*v for m, v in zip(masses, values)) / sum(masses)


def boundary(last):
    """Use the ideal grid from 0 to 1 on the active key column."""
    if not 0 <= last <= 1:
        raise ValueError("Keep the endpoints of this two-bit grid at 0 and 1.")
    scores = [0] * 30 + [1, last]
    values = [0] * 31 + [1]
    rounded = [round(3*s) / 3 for s in scores]
    return attention(scores, values), attention(rounded, values)


def main():
    print("Tokens      Keys    Values     Total bytes")
    for count in (31, 32, 33, 63, 64, 1024):
        keys, values = cache_bytes(count)
        print(f"{count:6} {keys:9,} {values:9,} {keys + values:9,}")
    before, after = boundary(last_score)
    print(f"Read before compression {before:.5f}")
    print(f"Read after compression  {after:.5f}")
    print("32 layers with 8 stored heads each")
    print(f"{32 * 8 * sum(cache_bytes(32768, width=128)):,} bytes")


if __name__ == "__main__":
    main()
