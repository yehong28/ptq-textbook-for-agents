"""Independent PTQTP-style file fixture. No accounting imports or model data."""
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory

ROWS, COLS, GROUP = 1024, 4096, 128
GROUPS = ROWS * COLS // GROUP
SCALES = Struct("<ee")  # Two little-endian binary16 coefficients.
HERE = Path(__file__).resolve().parent


def scales(g):
    # Exact binary16 values. Each group has a different coefficient pair.
    return (1 + g % 1024) / 1024, 1 + (1 + g // 1024) / 1024


def planes(phase):
    # Cycle through all nine possible trit pairs, shifting by group.
    return tuple(tuple(((i + phase) // stride) % 3 - 1 for i in range(GROUP))
                 for stride in (1, 3))


def pack(trits):
    return bytes(sum((trits[i + j] + 1) << (2 * j) for j in range(4))
                 for i in range(0, GROUP, 4))


def write_file(path, groups=GROUPS):
    payloads = [pack(a) + pack(b) for a, b in map(planes, range(9))]
    with path.open("xb") as out:
        for g in range(groups):
            out.write(payloads[g % 9])
            out.write(SCALES.pack(*scales(g)))


def verify(path, groups=GROUPS):
    expected = [planes(i) for i in range(9)]
    with path.open("rb") as src:
        for g in range(groups):
            for plane, want in enumerate(expected[g % 9]):
                data = src.read(GROUP // 4)
                got = tuple(((byte >> shift) & 3) - 1 for byte in data for shift in (0, 2, 4, 6))
                if got != want:
                    raise ValueError(f"group {g} plane {plane} mismatch")
            data = src.read(SCALES.size)
            if len(data) != SCALES.size or SCALES.unpack(data) != scales(g):
                raise ValueError(f"group {g} scale mismatch")
        if src.read(1):
            raise ValueError("unexpected trailing bytes")
    return path.stat().st_size


if __name__ == "__main__":
    with TemporaryDirectory(dir=HERE) as tmp:
        path = Path(tmp) / "planes.bin"
        write_file(path)
        measured = verify(path)
        print(f"Verified {2 * ROWS * COLS:,} trits and {2 * GROUPS:,} FP16 scales")
        print(f"{measured:,} bytes over {ROWS * COLS:,} weights = "
              f"{measured * 8 / (ROWS * COLS):.6f} bits/weight")
