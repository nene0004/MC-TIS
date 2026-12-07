"""Asymmetric spatial SAI for two interleaved carriers."""
import numpy as np
from ..basis.spatial import derivative, smooth, tangent

GROUPS = ([0, 2, 4, 6, 9, 11, 13, 15], [1, 3, 5, 7, 8, 10, 12, 14])


def decode(genes):
    x = np.asarray(genes, dtype=float)
    if x.shape != (17,) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected 17 genes in [0, 1]")
    blocks = x[:16].reshape(2, 8)
    centered = blocks - blocks.mean(axis=1, keepdims=True)
    if np.any(np.max(abs(centered), axis=1) < 1e-12):
        blocks = np.clip(blocks + 1e-6 * (np.arange(8)-3.5), 0, 1)
        centered = blocks - blocks.mean(axis=1, keepdims=True)
    ratio = np.exp(np.log(1/3) + x[16] * (np.log(3)-np.log(1/3)))
    budgets = 0.002 * np.array([ratio, 1]) / (1+ratio)
    currents = np.zeros((2, 16))
    for k, contacts in enumerate(GROUPS):
        currents[k, contacts] = centered[k] / centered[k].clip(min=0).sum() * budgets[k]
    return currents


class Scorer:
    def __init__(self, basis, target):
        self.basis = basis
        self.target = target
        self.gradients = {}
        for name, n in basis.nerves.items():
            projected = np.einsum("pnv,nv->np", n.field, tangent(n.arc, n.points))
            smoothed, _ = smooth(n.arc, projected, 0.006, 2)
            mask = (n.arc >= n.roi[0]) & (n.arc <= n.roi[1])
            if mask.sum() < 3:
                raise ValueError(f"Too few ROI samples for {name}")
            self.gradients[name] = derivative(n.arc, smoothed)[mask].T

    def evaluate(self, currents):
        voltage = self.basis.voltages(currents)
        magnitude = {n: np.abs(voltage @ gradient) for n, gradient in self.gradients.items()}
        first, second = magnitude[self.target]
        common = 2*np.minimum(first, second)
        peak = np.argmax(common)
        target = common[peak]
        if target <= 0:
            return np.inf, np.inf, 0.
        balance = min(first[peak], second[peak]) / max(first[peak], second[peak])
        exposure = max(v.sum(axis=0).max() for n, v in magnitude.items() if n != self.target)
        return -float(target), float(exposure/target), float(balance)
