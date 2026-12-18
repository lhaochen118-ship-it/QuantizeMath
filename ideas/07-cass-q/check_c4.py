"""Exact integer examples for C4. No model, floating-point kernels or datasets."""
import unittest


def energy(matrix):
    return sum(x*x for row in matrix for x in row)


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def multiply(left, right):
    return [[sum(x*y for x, y in zip(row, col, strict=True)) for col in transpose(right)] for row in left]


def trace(matrix):
    return sum(row[i] for i, row in enumerate(matrix))


class C4(unittest.TestCase):
    def test_gram(self):
        # Columns are decay-weighted readouts. Last column is exactly zero.
        v = [[1, 2, 0], [2, -1, 0]]
        gram = multiply(v, transpose(v))
        self.assertEqual(gram, [[5, 0], [0, 5]])
        delta = [[2, -1], [0, 3], [-1, -1]]
        observed_sq = energy(multiply(delta, v))
        self.assertEqual(observed_sq, trace(multiply(multiply(delta, gram), transpose(delta))))
        self.assertEqual(observed_sq, 5 * energy(delta))
        self.assertLess(observed_sq, trace(gram) * energy(delta))

    def test_rank_one_and_invisible_direction(self):
        v = [[1, 2], [0, 0]]
        self.assertEqual(energy(multiply([[0, 1]], v)), 0)
        self.assertEqual(energy(multiply([[1, 0]], v)), energy(v))

    def test_signed_residual(self):
        # delta = local + residual. A bound using only the first term is unsafe.
        v = [[1], [0]]
        local, delta = [[0, 3]], [[2, 3]]
        self.assertEqual(energy(multiply(local, v)), 0)
        self.assertEqual(energy(multiply(delta, v)), 4)
        residual = [[2, 0]]
        self.assertLessEqual(energy(multiply(delta, v)), energy(residual)*energy(v))

    def test_rayleigh_is_not_an_upper_bound(self):
        gram = [[9, 0], [0, 1]]
        x = [[0], [1]]
        self.assertEqual(multiply(gram, x), x)
        self.assertLess(1, gram[0][0])


if __name__ == "__main__":
    unittest.main()
