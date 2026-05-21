"""
mellin.py — Mellin Transform (diskrit)
Sesuai jurnal: Persamaan (2), parameter s=2, t=2
"""
import numpy as np


def mellin(blocks: np.ndarray, s: float = 2.0, t: float = 2.0) -> np.ndarray:
    """
    Terapkan Mellin Transform pada array blok koefisien.
    Sifat utama: invarian terhadap perubahan skala dan rotasi.
    """
    result = np.zeros_like(blocks, dtype=np.float64)
    for b in range(len(blocks)):
        h, w = blocks[b].shape
        for x in range(h):
            for y in range(w):
                wx = (x + 1) ** (s - 1)
                wy = (y + 1) ** (t - 1)
                result[b, x, y] = blocks[b, x, y] * wx * wy
    return result


def imellin(blocks: np.ndarray, s: float = 2.0, t: float = 2.0) -> np.ndarray:
    """Inverse Mellin — bagi dengan bobot yang sama."""
    result = np.zeros_like(blocks, dtype=np.float64)
    for b in range(len(blocks)):
        h, w = blocks[b].shape
        for x in range(h):
            for y in range(w):
                wx = (x + 1) ** (s - 1)
                wy = (y + 1) ** (t - 1)
                w_total = wx * wy
                result[b, x, y] = blocks[b, x, y] / w_total if abs(w_total) > 1e-10 else 0.0
    return result
