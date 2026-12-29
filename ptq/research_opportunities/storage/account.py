"""Byte accounting for specified PTQ layouts. Standard library, Python 3.10+."""
from dataclasses import asdict, dataclass, fields, replace
from math import ceil, isfinite, lcm


def _whole(**values):
    for name, value in values.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")


def _positive(**values):
    _whole(**values)
    for name, value in values.items():
        if not value:
            raise ValueError(f"{name} must be positive")


def _ceildiv(n, d):
    return (n + d - 1) // d


def _slack(bits, multiple=8):
    return -bits % multiple


@dataclass(frozen=True)
class Bill:
    """All components after logical_bits are physically charged, in bits."""
    elements: int
    logical_bits: float
    codes_bits: int = 0
    scales_bits: int = 0
    zeros_bits: int = 0
    books_bits: int = 0
    exceptions_bits: int = 0
    indices_bits: int = 0
    protected_bits: int = 0
    padding_bits: int = 0
    extra_bits: int = 0

    @property
    def total_bytes(self):
        size = sum(getattr(self, f.name) for f in fields(self)[2:])
        if size % 8:
            raise ArithmeticError("physical total has a partial byte")
        return size // 8

    def report(self):
        return dict(asdict(self), total_bytes=self.total_bytes,
                    logical_bps=self.logical_bits / self.elements if self.elements else None,
                    stored_bps=8 * self.total_bytes / self.elements if self.elements else None)


def combine(*bills):
    """Sum disjoint allocations. Count shared books and other shared data only once."""
    return Bill(**{f.name: sum(getattr(b, f.name) for b in bills) for f in fields(Bill)})


def matrix(rows, cols, bits, *, slot_bits=None, vector=1, group=None,
           scale_bits=0, zero_bits=0, row_scale_bits=0, pad_to=1, align_bytes=1,
           exceptions=0, exception_bits=16, index_bytes=0,
           books=0, entries=0, centroid_bits=16, extra_bytes=0):
    """One matrix. bits and slot_bits are per code, vector is scalars per code.
    Rows are separately packed. Side arrays are byte-rounded independently.
    For a fully protected cache, rows=0 keeps any resident codebook allocation.
    """
    if type(bits) not in (int, float) or not isfinite(bits) or bits < 0:
        raise ValueError("bits must be finite and non-negative")
    slot = ceil(bits) if slot_bits is None else slot_bits
    _positive(cols=cols, vector=vector, pad_to=pad_to, align_bytes=align_bytes,
              exception_bits=exception_bits, centroid_bits=centroid_bits)
    _whole(rows=rows, slot_bits=slot, scale_bits=scale_bits, zero_bits=zero_bits,
           row_scale_bits=row_scale_bits, exceptions=exceptions, index_bytes=index_bytes,
           books=books, entries=entries, extra_bytes=extra_bytes)
    if slot < bits:
        raise ValueError("slot_bits is smaller than the logical code")
    if bool(entries) != bool(books) or (entries and (entries - 1).bit_length() > slot):
        raise ValueError("provide books and entries together with enough bits per index")
    if exceptions > rows * cols:
        raise ValueError("more sparse exceptions than original elements")
    stride = lcm(vector, pad_to)
    padded = _ceildiv(cols, stride) * stride
    group = padded if group is None else group
    _positive(group=group)
    groups = rows * _ceildiv(padded, group)
    live = _ceildiv(cols, vector) * slot
    payload = padded // vector * slot
    pad = rows * (payload - live + _slack(payload, 8 * align_bytes))
    side = (groups * scale_bits, rows * row_scale_bits, groups * zero_bits,
            books * entries * vector * centroid_bits, exceptions * exception_bits)
    pad += sum(_slack(s) for s in side)
    return Bill(rows * cols, rows * cols * bits / vector,
                codes_bits=rows * live, scales_bits=side[0] + side[1], zeros_bits=side[2],
                books_bits=side[3], exceptions_bits=side[4], indices_bits=8 * exceptions * index_bytes,
                padding_bits=pad, extra_bits=8 * extra_bytes)


def cache(tokens, dim, bits, *, batch=1, layers=1, heads=1, streams=2,
          window=0, anchors=0, overlap=0, anchor_bytes=0, protected_bits=16,
          retain_codes=False, **layout):
    """One cache slice. A row is a single token, head, layer and K or V stream.
    The anchor list is shared by heads and streams per batch item and layer.
    """
    _positive(tokens=tokens, batch=batch, layers=layers, heads=heads, streams=streams,
              protected_bits=protected_bits)
    _whole(window=window, anchors=anchors, overlap=overlap, anchor_bytes=anchor_bytes)
    if type(retain_codes) is not bool:
        raise ValueError("retain_codes must be true or false")
    window = min(tokens, window)
    protected = window + anchors - overlap
    if overlap > min(window, anchors) or protected > tokens:
        raise ValueError("anchor and window counts imply an impossible union")
    copies = batch * layers * heads * streams
    cold = tokens - protected
    bill = matrix((tokens if retain_codes else cold) * copies, dim, bits, **layout)
    fp = protected * dim * protected_bits
    nominal = cold * dim * bits / layout.get("vector", 1) + fp
    return replace(bill, elements=tokens * dim * copies, logical_bits=nominal * copies,
                   protected_bits=fp * copies, padding_bits=bill.padding_bits + copies * _slack(fp),
                   indices_bits=bill.indices_bits + 8 * batch * layers * anchors * anchor_bytes)


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python account.py layout.json")
    try:
        config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Cannot read layout: {exc}") from None
    if not isinstance(config, list) or not config:
        raise SystemExit("Supply a nonempty list of matrix or cache objects")
    items = []
    for i, spec in enumerate(config, 1):
        if not isinstance(spec, dict) or spec.get("kind") not in ("matrix", "cache"):
            raise SystemExit(f"Part {i} must specify kind matrix or cache")
        kind = spec.pop("kind")
        try:
            items.append({"matrix": matrix, "cache": cache}[kind](**spec))
        except (TypeError, ValueError, OverflowError) as exc:
            raise SystemExit(f"Part {i} ({kind}): {exc}") from None
    print(json.dumps(dict(parts=[b.report() for b in items], total=combine(*items).report()), indent=2))
