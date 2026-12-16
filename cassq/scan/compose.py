"""Temporal-order affine composition (re-exported from the algebras).

``compose(alg, L, R)`` = R o L = (A_R A_L, A_R b_L + b_R): L happens first.
"""
from ..model.affine_summary import Summary


def compose(alg, L: Summary, R: Summary) -> Summary:
    return alg.compose(L, R)


def compose_many(alg, maps):
    acc = maps[0]
    for m in maps[1:]:
        acc = alg.compose(acc, m)
    return acc
