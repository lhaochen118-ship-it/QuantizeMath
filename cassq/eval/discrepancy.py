"""T3 helpers: observed discrepancy between two implementations and its
certified bound E_P + E_D."""
import torch


def discrepancy(hP, hD):
    return torch.linalg.vector_norm(hP - hD, dim=-1)


def check(hP, hD, EP, ED):
    d = discrepancy(hP, hD)
    return d, EP + ED, bool((d <= EP + ED).all())
