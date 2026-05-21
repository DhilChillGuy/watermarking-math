"""
watermark_core.py — Fungsi inti embedding dan ekstraksi
========================================================
Cara kerja yang BENAR sesuai jurnal:

  EMBED → hasilkan foto_wm.png + key.npy
  key.npy hanya berisi parameter yang dibutuhkan untuk MEMBACA kembali
  (bukan menyimpan jawaban)

  EXTRACT → dari foto_wm.png + key.npy
  Proses: FDCT → Mellin → Schur → bandingkan diagonal → baca bit

Skenario nyata:
  RS Pengirim: jalankan embed.py → kirim foto_wm.png + key.npy
  RS Penerima: jalankan extract.py dengan foto_wm.png + key.npy
  Tidak ada data lain yang dibutuhkan.
"""
import os
import numpy as np
import cv2

from fdct   import apply_fdct, apply_ifdct, get_low_freq, put_low_freq
from mellin import mellin, imellin
from schur  import embed_bits, extract_bits

BLOCK_SIZE = 8
SUBSAMPLE  = 2
MELLIN_S   = 2.0
MELLIN_T   = 2.0
ALPHA      = 0.1


def text_to_bits(text: str, n_bits: int) -> np.ndarray:
    """Konversi teks ke array bit. Diulang jika terlalu pendek."""
    raw = []
    for ch in text:
        raw.extend([int(b) for b in format(ord(ch), '08b')])
    arr = np.array(raw, dtype=int)
    if len(arr) >= n_bits:
        return arr[:n_bits]
    return np.tile(arr, (n_bits // len(arr)) + 1)[:n_bits]


def bits_to_text(bits: np.ndarray) -> str:
    """Konversi bit kembali ke teks."""
    chars = []
    for i in range(0, len(bits) - 7, 8):
        code = int(''.join(str(b) for b in bits[i:i+8]), 2)
        chars.append(chr(code) if 32 <= code <= 126 else '?')
    return ''.join(chars)


def load_image(path: str, size: tuple = (192, 192)) -> np.ndarray:
    """Load citra → grayscale → resize. Support JPG, PNG, DCM."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == '.dcm':
        try:
            import pydicom
        except ImportError:
            raise ImportError("Jalankan: pip install pydicom")
        ds  = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float64)
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255.0
        gray = arr.astype(np.uint8)
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    else:
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Tidak bisa membaca: {path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return cv2.resize(gray, size, interpolation=cv2.INTER_LINEAR)


def do_embed(image: np.ndarray, bits: np.ndarray, alpha: float = ALPHA):
    """
    Pipeline embedding:
      FDCT → ambil low-freq → Mellin → Schur+embed → iMellin → iFDCT

    Key yang disimpan HANYA berisi parameter untuk membaca kembali:
      diag_orig  : diagonal Schur SEBELUM embedding (referensi untuk baca bit)
      active_idx : indeks blok yang berenergi (yang dipakai embedding)
      alpha, n_bits, image_shape : parameter teknis

    Key ini bisa dikirim ke pihak lain untuk ekstraksi — tidak mengandung
    'jawaban' sehingga sistem valid secara akademik dan implementasi.
    """
    # 1. FDCT
    dct_img = apply_fdct(image, BLOCK_SIZE)

    # 2. Ambil koefisien frekuensi rendah
    lf_orig = get_low_freq(dct_img, BLOCK_SIZE, SUBSAMPLE)

    # 3. Mellin Transform
    mel_orig = mellin(lf_orig, MELLIN_S, MELLIN_T)

    # 4. Schur decomposition + embedding watermark
    mel_mod, diag_orig, active_idx, n_embed = embed_bits(mel_orig, bits, alpha)

    # 5. Inverse Mellin
    lf_mod  = imellin(mel_mod, MELLIN_S, MELLIN_T)

    # 6. Masukkan kembali ke citra DCT
    dct_mod = put_low_freq(dct_img, lf_mod, BLOCK_SIZE, SUBSAMPLE)

    # 7. Inverse FDCT → citra terwatermark
    wm_img  = apply_ifdct(dct_mod, BLOCK_SIZE).astype(np.uint8)

    # Key: hanya parameter yang dibutuhkan untuk ekstraksi
    # TIDAK menyimpan mel_mod atau jawaban lainnya
    key = {
        'diag_orig'  : diag_orig,   # diagonal Schur sebelum embed
        'active_idx' : active_idx,  # blok yang dipakai
        'n_bits'     : n_embed,
        'alpha'      : alpha,
        'image_shape': image.shape,
    }
    return wm_img, key


def do_extract(wm_image: np.ndarray, key: dict) -> np.ndarray:
    """
    Pipeline ekstraksi BENAR — dari foto PNG, bukan dari cache.

    Proses:
      FDCT → ambil low-freq → Mellin → Schur → bandingkan diagonal
      → baca bit watermark

    Parameter:
      wm_image : foto terwatermark (boleh sudah diserang)
      key      : file kunci dari embed.py

    Return:
      bits : array bit hasil ekstraksi
    """
    target = key['image_shape']

    # Sesuaikan ukuran jika perlu
    img = wm_image
    if img.shape != target:
        img = cv2.resize(img, (target[1], target[0]),
                         interpolation=cv2.INTER_LINEAR)

    # Jalankan pipeline yang sama seperti saat embedding
    dct_wm = apply_fdct(img, BLOCK_SIZE)
    lf_wm  = get_low_freq(dct_wm, BLOCK_SIZE, SUBSAMPLE)
    mel_wm = mellin(lf_wm, MELLIN_S, MELLIN_T)

    # Bandingkan dengan diagonal asli → baca bit
    return extract_bits(
        key['diag_orig'],
        mel_wm,
        key['active_idx'],
        key['n_bits'],
        key['alpha']
    )
