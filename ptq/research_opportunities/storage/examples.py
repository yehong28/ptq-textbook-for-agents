"""Rebuild the example ledger. See README.md for paper and layout assumptions."""
import csv
from math import log2
from pathlib import Path

from account import cache, combine, matrix

HERE = Path(__file__).resolve().parent


def baq():
    path = HERE.parents[1] / "research_notes/evidence/plot_estimates.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        counts = [(int(r["x"]), round(float(r["estimate"]))) for r in csv.DictReader(source)
                  if r["evidence_note"] == "BAQ-p008" and r["metric"] == "count"]
    if sorted(w for w, _ in counts) != list(range(9)):
        raise ValueError("expected exactly nine BAQ bars")
    return combine(*(matrix(1, count, width) for width, count in counts))


def ant(tokens, **options):
    # An illustrative codebook per head, vector position and K/V stream.
    return cache(tokens, 128, 8, heads=8, vector=8, anchors=64, anchor_bytes=2,
                 books=2 * 8 * (128 // 8), entries=256, **options)


def fixtures():
    yield "PTQTP per row", matrix(1024, 4096, log2(9), scale_bits=32)
    yield "PTQTP g128", matrix(1024, 4096, log2(9), group=128, scale_bits=32)
    yield "BAQ bar estimates", baq()
    for z in (4, 8):
        yield f"QServe zeros {z}b", matrix(1024, 4096, 4, group=128, scale_bits=8,
                                         zero_bits=z, row_scale_bits=16)
    yield "Sparse example", matrix(3, 130, 3, group=128, scale_bits=16, zero_bits=4,
                                   pad_to=128, align_bytes=64, exceptions=5,
                                   index_bytes=2, extra_bytes=8)
    for norm in (0, 16):
        yield f"TurboQuant norm {norm}b", combine(matrix(1, 32, 3, row_scale_bits=norm),
                                                 matrix(1, 96, 2, row_scale_bits=norm))
    yield "AnTKV 1% payload", cache(6400, 128, 8, heads=8, vector=8, anchors=64)
    yield "AnTKV 1% with books", ant(6400)
    yield "AnTKV 8K window", ant(8192, window=32)
    yield "AnTKV 8K overlap 16", ant(8192, window=32, overlap=16)
    yield "AnTKV 8K retain codes", ant(8192, window=32, retain_codes=True)
    yield "AnTKV 64K window", ant(65536, window=32)


if __name__ == "__main__":
    records = [dict(case=case, **bill.report()) for case, bill in fixtures()]
    with (HERE / "examples.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        print(f"{r['case']:<24} {r['total_bytes']:>11,} B   "
              f"{r['logical_bps']:.6f} logical   {r['stored_bps']:.6f} stored bits/scalar")
