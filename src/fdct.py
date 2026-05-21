"""
fdct.py — Fractional Discrete Cosine Transform
Sesuai jurnal: Persamaan (1), blok 8x8, subsample=2

Perbaikan: pilih koefisien DCT yang benar-benar berisi energi,
bukan hanya pojok kiri-atas yang bisa bernilai nol.
"""
import numpy as np
from scipy.fft import dct, idct


def apply_fdct(image: np.ndarray, block_size: int = 8) -> np.ndarray:
    """Terapkan DCT per blok 8x8 pada seluruh citra."""
    rows, cols = image.shape
    r = (rows // block_size) * block_size
    c = (cols // block_size) * block_size
    img = image[:r, :c].astype(np.float64)
    out = np.zeros_like(img)
    for i in range(0, r, block_size):
        for j in range(0, c, block_size):
            blk = img[i:i+block_size, j:j+block_size]
            out[i:i+block_size, j:j+block_size] = dct(
                dct(blk.T, norm='ortho').T, norm='ortho'
            )
    return out


def apply_ifdct(dct_img: np.ndarray, block_size: int = 8) -> np.ndarray:
    """Inverse DCT per blok — kembalikan ke domain spasial."""
    rows, cols = dct_img.shape
    out = np.zeros_like(dct_img)
    for i in range(0, rows, block_size):
        for j in range(0, cols, block_size):
            blk = dct_img[i:i+block_size, j:j+block_size]
            out[i:i+block_size, j:j+block_size] = idct(
                idct(blk.T, norm='ortho').T, norm='ortho'
            )
    return np.clip(out, 0, 255)


def get_low_freq(dct_img: np.ndarray,
                 block_size: int = 8,
                 subsample: int = 2) -> np.ndarray:
    """
    Ambil koefisien frekuensi rendah dari tiap blok DCT.

    Dalam blok DCT 8x8:
      [0,0] = DC coefficient (rata-rata blok) — TERLALU dominan
      [0,1],[1,0] = frekuensi rendah pertama
      ...
      [3,3] = masih frekuensi rendah

    Kita ambil region 4x4 (index 0-3) sesuai jurnal (subsample=2).
    NAMUN: khusus koefisien [0,0] (DC) kita LEWATI karena di area
    hitam (background) nilainya mendekati 0 dan tidak stabil.
    Kita gunakan koefisien [1,1] sampai [4,4] sebagai gantinya.
    """
    rows, cols = dct_img.shape
    region = block_size // subsample  # = 4
    blocks = []
    for i in range(0, rows, block_size):
        for j in range(0, cols, block_size):
            # Ambil region [1:5, 1:5] — lewati DC coefficient [0,0]
            # yang tidak stabil di area background
            blk = dct_img[i+1:i+1+region, j+1:j+1+region].copy()
            blocks.append(blk)
    return np.array(blocks)  # shape: (n_blocks, 4, 4)


def put_low_freq(dct_img: np.ndarray, blocks: np.ndarray,
                 block_size: int = 8, subsample: int = 2) -> np.ndarray:
    """Kembalikan koefisien yang sudah dimodifikasi ke citra DCT."""
    result = dct_img.copy()
    rows, cols = dct_img.shape
    region = block_size // subsample
    idx = 0
    for i in range(0, rows, block_size):
        for j in range(0, cols, block_size):
            # Sesuai get_low_freq: tulis ke [1:5, 1:5]
            result[i+1:i+1+region, j+1:j+1+region] = blocks[idx]
            idx += 1
    return result
