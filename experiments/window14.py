"""Store each positive scale as a fixed-width offset from the minimum."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

from qcalib.angular import HEADER
from qcalib.shared_pack import bits, encode, restore

EXTRA = struct.Struct("<HB")


def pack(buf, shared, rounded):
    _, m, d, b, g = HEADER.unpack_from(buf)
    n = m * d // 32
    h = np.frombuffer(buf, "<u2", n, 15)
    shift = 2 if rounded else 0
    h = h >> shift
    low = int(h.min())
    width = (int(h.max()) - low).bit_length()
    tag = (b"JW" if shared else b"RW") + (b"14" if rounded else b"16")
    payload = encode(buf, shared)
    return (
        HEADER.pack(tag, m, d, b, g)
        + EXTRA.pack(low, width)
        + bits(h - low, width)
        + payload[15 + n * (16 if shared else 14) // 8 :]
    )


def decode(buf):
    tag, m, d, b, g = HEADER.unpack_from(buf)
    lo, w = EXTRA.unpack_from(buf, 15)
    n = m * d // 32
    raw = np.unpackbits(np.frombuffer(buf, "u1", n * w // 8, 18), bitorder="little")
    h = (raw.reshape(n, w) @ (1 << np.arange(w, dtype="u2")) + lo) << (
        2 if tag.endswith(b"14") else 0
    )
    tail = buf[18 + n * w // 8 :]
    if tag.startswith(b"JW"):
        return restore(
            HEADER.pack(b"JS14", m, d, b, g) + h.astype("<u2").tobytes() + tail
        )
    tmp = restore(HEADER.pack(b"RS14", m, d, b, g) + bits(h >> 2, 14) + tail)
    return tmp[:15] + h.astype("<u2").tobytes() + tmp[15 + 2 * n :]


def trial(root, mode):
    shared = mode.startswith("J")
    rounded = mode.endswith("14")
    src = hashlib.sha256()
    sha = hashlib.sha256()
    dst = hashlib.sha256()
    items = []
    for i in range(28):
        for k in ("attn", "out", "mlp", "down"):
            buf = (root / f"{mode[0]}{i}.{k}").read_bytes()
            src.update(buf)
            if rounded:
                buf = restore(encode(buf, False))
            p = pack(buf, shared, rounded)
            assert decode(p) == buf
            sha.update(buf)
            dst.update(p)
            items.append([i, k, len(p), *EXTRA.unpack_from(p, 15)])
    return dict(
        mode=mode,
        items=items,
        src=src.hexdigest(),
        expanded=sha.hexdigest(),
        packed=dst.hexdigest(),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    results = [trial(root, m) for m in ("J", "R14", "R", "J14")]
    Path("experiments/results/angular/schur/window14.json").write_text(
        json.dumps(dict(argv=sys.argv, rows=results)) + "\n"
    )
