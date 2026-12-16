"""Affine segment summaries (A, b) and the two algebras used by CASS-Q.

A summary represents the affine map h -> A h + b of a contiguous interval.
Composition order is temporal: ``compose(L, R)`` means "L happens first,
then R", i.e. (A_R A_L, A_R b_L + b_R).

Two batched algebras (leading dimension H = independent recurrences, e.g.
heads) share one interface:

* ``ScalarDecayAlgebra``: A is a scalar per recurrence (shape (H,)), b has
  shape (H, d). This is the Mamba2 SSD case (A_t = exp(dt_t * a_h) * I).
* ``MatrixAlgebra``: A has shape (H, n, n), b has shape (H, n). Generic,
  used for non-normal adversarial tests.

All arithmetic is float64. Every function that bounds floating-point error
uses the unit roundoff U64 = 2**-53 and gamma_k = k u / (1 - k u).
"""
from dataclasses import dataclass

import torch

DT = torch.float64
U64 = 2.0 ** -53


def gamma(k: int, u: float = U64) -> float:
    if k * u >= 1:
        raise ValueError("gamma_k undefined: k*u >= 1")
    return k * u / (1 - k * u)


@dataclass
class Summary:
    A: torch.Tensor
    b: torch.Tensor


class ScalarDecayAlgebra:
    name = "scalar_decay"

    def compose(self, L: Summary, R: Summary) -> Summary:
        return Summary(A=R.A * L.A, b=R.A[:, None] * L.b + R.b)

    def apply(self, S: Summary, h: torch.Tensor) -> torch.Tensor:
        return S.A[:, None] * h + S.b

    def a_apply(self, A: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return A[:, None] * v

    def a_mul(self, A1: torch.Tensor, A2: torch.Tensor) -> torch.Tensor:
        """Matrix product A1 @ A2 (A1 applied after A2)."""
        return A1 * A2

    def a_norm(self, A: torch.Tensor) -> torch.Tensor:
        return A.abs()

    def a_absnorm(self, A: torch.Tensor) -> torch.Tensor:
        """Upper bound on || |A| ||_2 (entrywise absolute value)."""
        return A.abs()

    def b_norm(self, b: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(b, dim=-1)

    def identity_A(self, H: int) -> torch.Tensor:
        return torch.ones(H, dtype=DT)

    def zeros_A(self, H: int) -> torch.Tensor:
        return torch.zeros(H, dtype=DT)

    def a_dim(self, A: torch.Tensor) -> int:
        return 1

    def compose_fp_bound(self, L: Summary, R: Summary):
        """Bounds on || fl(compose) - compose || for (A, b), per recurrence.

        A: one multiplication, |fl(xy) - xy| <= u |xy|.
        b: elementwise a*x + y with at most 2 roundings:
           |fl - exact| <= gamma_2 (|a||x| + |y|) elementwise.
        """
        eA = U64 * (R.A * L.A).abs()
        eb = gamma(2) * (R.A.abs() * self.b_norm(L.b) + self.b_norm(R.b))
        return eA, eb


class MatrixAlgebra:
    name = "matrix"

    def compose(self, L: Summary, R: Summary) -> Summary:
        return Summary(A=R.A @ L.A,
                       b=(R.A @ L.b[..., None])[..., 0] + R.b)

    def apply(self, S: Summary, h: torch.Tensor) -> torch.Tensor:
        return (S.A @ h[..., None])[..., 0] + S.b

    def a_apply(self, A, v):
        return (A @ v[..., None])[..., 0]

    def a_mul(self, A1, A2):
        return A1 @ A2

    def a_norm(self, A):
        return torch.linalg.matrix_norm(A, ord=2)

    def a_absnorm(self, A):
        return torch.linalg.matrix_norm(A, ord="fro")

    def b_norm(self, b):
        return torch.linalg.vector_norm(b, dim=-1)

    def identity_A(self, H, n):
        return torch.eye(n, dtype=DT).expand(H, n, n).clone()

    def zeros_A(self, H, n):
        return torch.zeros(H, n, n, dtype=DT)

    def a_dim(self, A):
        return A.shape[-1]

    def compose_fp_bound(self, L: Summary, R: Summary):
        """Standard bounds (Higham, Accuracy & Stability, Sec. 3.5):
        |fl(AB) - AB| <= gamma_n |A||B| elementwise, so
        ||.||_2 <= ||.||_F <= gamma_n ||A||_F ||B||_F; for the vector part
        fl(A x + y) has <= n+1 roundings per entry.
        """
        n = L.A.shape[-1]
        fA = torch.linalg.matrix_norm
        eA = gamma(n) * fA(R.A, ord="fro") * fA(L.A, ord="fro")
        eb = gamma(n + 1) * (fA(R.A, ord="fro") * self.b_norm(L.b)
                             + self.b_norm(R.b))
        return eA, eb
