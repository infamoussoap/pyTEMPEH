"""Directed interval spectral enclosures for the witnesses."""


import numpy as np
from mpmath import iv


def point_matrix(values):
    """Interpret the real and imaginary binary64 entries exactly."""
    return iv.matrix([[iv.mpc(float(z.real), float(z.imag)) for z in row]
                      for row in values])


def infinity_norm(matrix):
    return max(iv.fsum(abs(z) for z in row).b for row in matrix.tolist())


def widen(matrix, radius):
    e = iv.mpf([-radius.b, radius.b])
    square = iv.mpc(e, e)
    return iv.matrix([[z + square for z in row] for row in matrix.tolist()])


def preconditioner(matrix, approximate_inverse):
    inverse = point_matrix(approximate_inverse)
    defect = infinity_norm(iv.eye(matrix.rows) - inverse * matrix)
    if not defect < 1:
        raise ValueError(f"Unverified inverse (Neumann defect {defect})")

    return inverse, defect


def dyadic(value):
    return iv.mpf(value.numerator) / value.denominator


def interval_basis(matrix, eigenvectors, refine=False):
    basis = point_matrix(eigenvectors)
    inverse, defect = preconditioner(basis, np.linalg.inv(eigenvectors))
    if refine:
        improved = inverse + (iv.eye(basis.rows) - inverse * basis) * inverse
        inverse = iv.matrix([[iv.mpc(z.real.mid.a, z.imag.mid.a) for z in row]
                             for row in improved.tolist()])
        defect = infinity_norm(iv.eye(basis.rows) - inverse * basis)
        if not defect < 1:
            raise ValueError("The refined basis inverse was not verified")

    multiplier = defect / (1 - defect)
    enclosed_inverse = widen(inverse, multiplier * infinity_norm(inverse))
    mapped = inverse * matrix * basis
    enclosed_matrix = widen(mapped, multiplier * infinity_norm(mapped))
    return basis, enclosed_inverse, enclosed_matrix


def gershgorin_boxes(matrix):
    boxes = []
    for i, row in enumerate(matrix.tolist()):
        radius = iv.fsum(abs(z) for j, z in enumerate(row) if i != j).b
        boxes.append(row[i] + iv.mpc([-radius, radius], [-radius, radius]))

    return boxes


def signed_index(boxes):
    if any(box.real.a <= 0 <= box.real.b for box in boxes):
        raise ValueError("A bracket endpoint was not verified hyperbolic")

    return sum(int(box.real.a > 0) for box in boxes)
