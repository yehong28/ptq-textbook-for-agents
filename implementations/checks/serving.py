"""Small independent checks for the four cache and serving walkthroughs.

Run with Python 3.10+ and no dependencies. Only synthetic scalars, byte counts
and integer endpoints are tested. No cloned module, model or kernel is loaded.
The results cannot establish throughput, allocator peaks, model quality, or
which settings were actually used for a published experiment.
"""

from fractions import Fraction
from struct import pack, unpack


def check_kivi() -> None:
    """Compare append/evict bookkeeping with a layout-based byte count."""
    width, group, residual, bits = 128, 32, 128, 2
    examples = [0, 1, 2, 3] * 4
    word = sum(code << (bits * i) for i, code in enumerate(examples))
    assert word == 0xE4E4E4E4
    assert [(word >> (bits * i)) & 3 for i in range(16)] == examples

    # One KV head. A compressed scalar costs its code and two FP16
    # metadata entries per group. Count the stored tensors in whole words.
    def compressed_bytes(rows: int) -> int:
        count = rows * width
        assert count % group == 0 and (count * bits) % 32 == 0
        return 4 * ((count * bits) // 32) + 4 * (count // group)

    key_tail = value_tail = 127
    packed_keys = packed_values = 0
    observed = []
    for length in range(127, 258):
        if length > 127:
            key_tail += 1
            value_tail += 1
            # Current attention sees these rows before they are committed.
            if length in (128, 256):
                assert key_tail == residual
            if length == 129:
                assert value_tail == 129 and packed_values == 0
            if key_tail == residual:
                packed_keys += key_tail
                key_tail = 0
            if value_tail > residual:
                packed_values += 1
                value_tail -= 1
        assert key_tail == length % residual
        assert value_tail == min(length, residual)
        assert packed_keys + key_tail == packed_values + value_tail == length
        size = compressed_bytes(packed_keys) + compressed_bytes(packed_values)
        size += 2 * width * (key_tail + value_tail)
        if length <= 129:
            observed.append(size)
    assert observed == [65024, 38912, 39216]
    print(f"KIVI  T=127/128/129 bytes per KV head per layer {observed}, word {word:#x}")


def check_kvquant() -> None:
    """Fixed one-cluster assignments isolate the two weighting rules."""
    samples = [(0, 1, 1), (1, 1, 3)]  # normalized input, Fisher, half-range

    def center(use_ranges: bool) -> Fraction:
        weights = [f * (s**2 if use_ranges else 1) for _, f, s in samples]
        return Fraction(sum(x * w for (x, _, _), w in zip(samples, weights)), sum(weights))

    def original_error(c: Fraction) -> Fraction:
        return sum(f * (s * (x - c)) ** 2 for x, f, s in samples)

    plain, scaled = center(False), center(True)
    assert (plain, scaled) == (Fraction(1, 2), Fraction(9, 10))
    assert original_error(plain) == Fraction(5, 2)
    assert original_error(scaled) == Fraction(9, 10)
    assert 2 * 32 * 32768 * 4096 * 4 == 32 * 1024**3
    # Two dense 4-bit streams, two sets of 42 correction/index pairs,
    # plus a 16-entry float32 V lookup table at each reserved position.
    assert 2 * (4096 // 2 + 42 * (4 + 4)) + 16 * 4 == 4832
    print(f"KVQuant  Fisher center {plain}, range-weighted center {scaled}, reserved bytes 4832")


def check_deepcompressor() -> None:
    """Enumerate the PostScale integer endpoint model, with ties to even."""
    def endpoints(lo: int, hi: int) -> tuple[int, int]:
        step = max(1, round(Fraction(hi - lo, 15)))
        # uint4 minimum is zero, so the stored PostScale zero is -lo.
        def reconstruct(x: int) -> int:
            code = min(15, max(0, round(Fraction(x - lo, step))))
            return code * step + lo

        return reconstruct(lo), reconstruct(hi)

    tested = 0
    for hi in range(121):
        for lo in range(-120, hi + 1):
            lower, upper = endpoints(lo, hi)
            assert -127 <= lower <= upper <= 127, (lo, hi, lower, upper)
            tested += 1
    assert tested == 21901
    assert endpoints(-112, 121) == (-112, 128)
    outer, subscale, post_zero = Fraction(1, 8), 3, 8
    reconstructed = Fraction(5, 4)
    code = (round(reconstructed / outer) + post_zero) / subscale
    assert code == 6 and (code * subscale - post_zero) * outer == reconstructed
    print(f"deepcompressor  PostScale [-120,120] passes {tested} pairs, [-112,121] reconstructs upper 128")


def check_omniserve() -> None:
    """Use exact half-representable inputs to separate two sum conventions."""
    def half(value: float) -> float:
        return unpack("<e", pack("<e", value))[0]

    x, q = [127.0, 0.25], [1, 2]
    sx = half(max(map(abs, x)) / 127)
    a = [round(value / sx) for value in x]
    sw, scaled_zero = 1.0, 1.0
    weights = [sw * code - scaled_zero for code in q]
    integer_dot = sum(i * j for i, j in zip(a, q))
    epilogue = half(integer_dot * sw * sx - scaled_zero * half(sum(x)))
    reference = sum(sx * i * w for i, w in zip(a, weights))
    original = sum(v * w for v, w in zip(x, weights))
    assert (epilogue, reference, original) == (-0.25, 0.0, 0.25)
    assert epilogue - reference == scaled_zero * (sx * sum(a) - sum(x))
    # The same epilogue agrees exactly when the activation sum survives rounding.
    assert sum([127.0, 1.0]) == sx * sum(round(v / sx) for v in (127.0, 1.0))
    one_page = 64 * 8 * (128 // 2 + 4)
    total = 2 * one_page * 12000 * 32
    assert total == 26738688000
    print(f"omniserve  epilogue {epilogue}, rounded reference {reference}, cache bytes {total}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all numerical checks are active.")
    check_kivi()
    check_kvquant()
    check_deepcompressor()
    check_omniserve()
