"""
metrics.py — Metrik evaluasi: PSNR, SSIM, NCC, BER
Sesuai jurnal: Persamaan (8), (9), (10)
"""
import numpy as np
from skimage.metrics import structural_similarity as ssim_fn


def psnr(orig: np.ndarray, wm: np.ndarray) -> float:
    """PSNR dalam dB. Makin tinggi = makin tidak terlihat perubahannya."""
    mse = np.mean((orig.astype(np.float64) - wm.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(255.0 ** 2 / mse)


def ssim(orig: np.ndarray, wm: np.ndarray) -> float:
    """SSIM antara 0-1. Mendekati 1 = sangat mirip."""
    return ssim_fn(orig.astype(np.float64),
                   wm.astype(np.float64),
                   data_range=255.0)


def ncc(wm_asli: np.ndarray, wm_ekstrak: np.ndarray) -> float:
    """NCC antara 0-1. Mendekati 1 = watermark terekstrak sempurna."""
    I = wm_asli.astype(np.float64)
    J = wm_ekstrak.astype(np.float64)
    n = min(len(I), len(J))
    I, J = I[:n], J[:n]
    denom = np.sum(I ** 2)
    return float(np.sum(I * J) / denom) if denom > 0 else 0.0


def ber(wm_asli: np.ndarray, wm_ekstrak: np.ndarray) -> float:
    """BER = rasio bit yang salah. Mendekati 0 = lebih baik."""
    n = min(len(wm_asli), len(wm_ekstrak))
    return float(np.sum(wm_asli[:n] != wm_ekstrak[:n])) / n
