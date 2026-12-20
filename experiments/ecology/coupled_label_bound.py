"""Batched contrast equations for independent label proposals."""

from fractions import Fraction

import numpy as np

from .reduction import RADIUS, ReducedBatch, _inverse


FOLD = 1 / np.sqrt(3)


class LabelBatch(ReducedBatch):
    """Provide a separate Gaussian growth displacement for every trial."""

    def __init__(self, model):
        super().__init__(model, np.zeros(2 * model.m))
        exact = [[Fraction(float(value)) for value in row] for row in model.M]
        self.inverse = np.asarray(_inverse(exact), dtype=float)
        self.unshifted_base = self.base
        self.unshifted_h = self.h

    def set_shifts(self, shifts):
        plus, minus = shifts[:, ::2], shifts[:, 1::2]
        displacement = (plus + minus) / 2 @ self.inverse.T
        products = (np.abs(plus) + np.abs(minus)) / 2 @ np.abs(self.inverse.T)
        correction = 2 * self.model.gamma * self.model.theta
        self.base = self.unshifted_base + displacement
        self.h = self.unshifted_h + (plus - minus) / 2
        self.offset = -correction * displacement @ self.model.A.T

        self.h_error = self.gamma * (1 + np.abs(self.unshifted_h)
                                     + np.abs(plus) + np.abs(minus))
        self.base_error = self.gamma * (1 + np.abs(self.unshifted_base)
                                        + products)
        self.offset_error = self.gamma * (1 + abs(correction) * products
                                          @ np.abs(self.model.A.T))


def inside_label(d, target):
    """Check that the complete root box lies in the prescribed label."""
    value = d * target
    signed = value - RADIUS > FOLD + 1e-12
    central = np.abs(d) + RADIUS < FOLD - 1e-12
    return np.all(np.where(target == 0, central, signed), axis=1)
