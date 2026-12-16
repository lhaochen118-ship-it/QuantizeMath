"""Scan topologies built as ScanDAGs.

Reduction trees (single output = full interval):
    left (sequential), right, balanced, random(seed)
All-prefix scan networks (output t = node covering [0, t] for every t):
    sequential, kogge_stone, sklansky, brent_kung, blelloch
Chunked forms (leaves grouped into chunks of size c):
    chunked(c, inner, outer) - inner reduction tree per chunk, outer prefix
    network over chunk summaries; outputs at chunk ends (and optionally at
    every position via the within-chunk sequential prefix).
"""
import random as _random
from typing import List

from .scan_dag import ScanDAG

REDUCTIONS = ("left", "right", "balanced", "random")
PREFIX = ("sequential", "kogge_stone", "sklansky", "brent_kung", "blelloch")


# ---------------------------------------------------------------- reductions
def _reduce(dag: ScanDAG, ids: List[int], kind: str, rng=None) -> int:
    if len(ids) == 1:
        return ids[0]
    if kind == "left":
        acc = ids[0]
        for x in ids[1:]:
            acc = dag.compose(acc, x)
        return acc
    if kind == "right":
        acc = ids[-1]
        for x in reversed(ids[:-1]):
            acc = dag.compose(x, acc)
        return acc
    if kind == "balanced":
        m = len(ids) // 2
        return dag.compose(_reduce(dag, ids[:m], kind), _reduce(dag, ids[m:], kind))
    if kind == "random":
        m = rng.randint(1, len(ids) - 1)
        return dag.compose(_reduce(dag, ids[:m], kind, rng),
                           _reduce(dag, ids[m:], kind, rng))
    raise ValueError(kind)


def reduction(n: int, kind: str, seed: int = 0) -> ScanDAG:
    dag = ScanDAG(n, f"reduce_{kind}" + (f"_s{seed}" if kind == "random" else ""))
    ids = [dag.leaf(i) for i in range(n)]
    root = _reduce(dag, ids, kind, _random.Random(seed))
    dag.outputs[n - 1] = root
    dag.validate()
    return dag


# ------------------------------------------------------------ prefix networks
def _prefix(dag: ScanDAG, ids: List[int], kind: str) -> List[int]:
    """Return node ids p[i] covering [start(ids[0]), end(ids[i])]."""
    n = len(ids)
    if n == 1:
        return list(ids)
    if kind == "sequential":
        out = [ids[0]]
        for x in ids[1:]:
            out.append(dag.compose(out[-1], x))
        return out
    if kind == "kogge_stone":
        cur = list(ids)
        d = 1
        while d < n:
            nxt = list(cur)
            for i in range(d, n):
                nxt[i] = dag.compose(cur[i - d], cur[i])
            cur, d = nxt, 2 * d
        return cur
    if kind == "sklansky":
        m = (n + 1) // 2
        lo = _prefix(dag, ids[:m], kind)
        hi = _prefix(dag, ids[m:], kind)
        return lo + [dag.compose(lo[-1], x) for x in hi]
    if kind == "brent_kung":
        pairs = [dag.compose(ids[2 * k], ids[2 * k + 1]) for k in range(n // 2)]
        pp = _prefix(dag, pairs, kind)
        out = [ids[0]]
        for i in range(1, n):
            if i % 2 == 1:
                out.append(pp[(i - 1) // 2])
            else:
                out.append(dag.compose(pp[i // 2 - 1], ids[i]))
        return out
    if kind == "blelloch":
        # up-sweep: balanced reduction tree, remembering subtree totals
        def up(lo, hi):
            if hi - lo == 1:
                return ("leaf", ids[lo], lo)
            m = (lo + hi) // 2
            L, R = up(lo, m), up(m, hi)
            return ("node", dag.compose(L[1], R[1]), L, R)

        tree = up(0, n)
        out = [None] * n

        # down-sweep: exclusive prefix passed down (None = identity)
        def down(t, pre):
            if t[0] == "leaf":
                out[t[2]] = t[1] if pre is None else dag.compose(pre, t[1])
                return
            _, _, L, R = t
            down(L, pre)
            down(R, L[1] if pre is None else dag.compose(pre, L[1]))

        down(tree, None)
        return out
    raise ValueError(kind)


def prefix_scan(n: int, kind: str) -> ScanDAG:
    dag = ScanDAG(n, f"prefix_{kind}")
    ids = [dag.leaf(i) for i in range(n)]
    for t, nid in enumerate(_prefix(dag, ids, kind)):
        dag.outputs[t] = nid
    dag.validate()
    return dag


def chunked(n: int, chunk: int, inner: str = "left", outer: str = "sequential",
            all_positions: bool = False, first_leaf_alone: bool = False) -> ScanDAG:
    """Chunked scan. With ``first_leaf_alone`` leaf 0 (an init-state leaf) is
    its own chunk, so chunks cover positions 1.. in blocks of ``chunk``."""
    dag = ScanDAG(n, f"chunked{chunk}_{inner}_{outer}" + ("_all" if all_positions else ""))
    ids = [dag.leaf(i) for i in range(n)]
    blocks = []
    if first_leaf_alone:
        blocks.append([ids[0]])
        rest = ids[1:]
    else:
        rest = ids
    for s in range(0, len(rest), chunk):
        blocks.append(rest[s:s + chunk])
    sums = [_reduce(dag, b, inner, _random.Random(0)) for b in blocks]
    pref = _prefix(dag, sums, outer)
    for b, p in zip(blocks, pref):
        dag.outputs[dag.nodes[b[-1]].r] = p
    if all_positions:
        for bi, b in enumerate(blocks):
            if bi == 0:
                inner_pref = _prefix(dag, b, "sequential")
                for x in inner_pref[:-1]:
                    dag.outputs[dag.nodes[x].r] = x
                continue
            acc = pref[bi - 1]
            for x in b[:-1]:
                acc = dag.compose(acc, x)
                dag.outputs[dag.nodes[x].r] = acc
    dag.validate()
    return dag


def build(n: int, name: str, **kw) -> ScanDAG:
    if name in PREFIX:
        return prefix_scan(n, name)
    if name.startswith("reduce_"):
        return reduction(n, name[len("reduce_"):], **kw)
    raise ValueError(name)
