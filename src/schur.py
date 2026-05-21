"""
schur.py — Schur Decomposition untuk embedding watermark
Sesuai jurnal: Persamaan (3) dan (4)
Formula: F(x,y) = S(x,y) + alpha * W(x,y)

Fix utama: hanya embed ke blok yang punya energi (bukan background hitam)
"""
import numpy as np
from scipy.linalg import schur as scipy_schur


def embed_bits(blocks: np.ndarray,
               bits: np.ndarray,
               alpha: float = 0.1,
               energy_threshold: float = 0.5):
    """
    Sisipkan bit watermark hanya ke blok yang punya energi.

    Return:
      modified   : semua blok (yang berenergi sudah dimodifikasi)
      diag_orig  : diagonal T asli untuk blok berenergi
      active_idx : indeks blok yang dipakai untuk embedding
    """
    # Pilih blok yang punya energi cukup
    active_idx = []
    for i in range(len(blocks)):
        if np.sum(np.abs(blocks[i])) > energy_threshold:
            active_idx.append(i)

    modified   = blocks.copy()
    diag_orig  = {}
    n_embed    = min(len(bits), len(active_idx))

    for pos, idx in enumerate(active_idx):
        T, Q = scipy_schur(blocks[idx], output='real')
        diag = np.diag(T).copy()
        diag_orig[idx] = diag

        if pos < n_embed:
            w     = 1.0 if bits[pos] == 1 else -1.0
            T_mod = T.copy()
            for d in range(len(diag)):
                T_mod[d, d] += alpha * w
            modified[idx] = Q @ T_mod @ Q.T

    return modified, diag_orig, active_idx, n_embed


def extract_bits(diag_orig: dict,
                 mod_blocks: np.ndarray,
                 active_idx: list,
                 n_bits: int,
                 alpha: float = 0.1) -> np.ndarray:
    """
    Ekstrak bit dari blok berenergi menggunakan diag_orig yang tersimpan.
    """
    bits = np.zeros(n_bits, dtype=int)

    for pos, idx in enumerate(active_idx[:n_bits]):
        if idx not in diag_orig:
            continue
        T_mod, _ = scipy_schur(mod_blocks[idx], output='real')
        diag_mod  = np.diag(T_mod)
        diag_ref  = diag_orig[idx]
        diff      = np.mean(diag_mod - diag_ref)
        bits[pos] = 1 if diff > 0 else 0

    return bits
