"""Shared NumPy constants and pointwise functions for the 2D benchmark."""

import numpy as np


KAPPA = 0.2
A = 1 - KAPPA
MODES = ("origin", "diagonal+", "diagonal-", "antidiagonal+",
         "antidiagonal-", "mixed++", "mixed+-", "mixed-+", "mixed--")

s, d = np.sqrt(0.4), np.sqrt(1.2)
a = np.sqrt(0.6)
EQUILIBRIA = np.array([(0, 0), (1, 1), (-1, -1), (a, -a), (-a, a)]
                      + [((i*s + j*d)/2, (i*s - j*d)/2)
                         for i, j in ((1, 1), (1, -1), (-1, 1), (-1, -1))])


def residual(x):
    return A*x - x**3 + KAPPA*x[..., ::-1]


def diagonal(x):
    return A - 3*x**2


def determinant(x):
    diag = diagonal(x)
    return diag[..., 0]*diag[..., 1] - KAPPA**2
