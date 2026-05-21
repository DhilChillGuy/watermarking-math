"""
stn_module.py — Spatial Transformer Network (STN)
==================================================
Kontribusi utama: koreksi geometri sebelum ekstraksi.

Pendekatan yang BENAR untuk STN tanpa training:
  Gunakan Phase Correlation untuk mendeteksi PERGESERAN,
  dan Log-Polar transform untuk mendeteksi ROTASI dan SCALING.

  Ini bekerja dengan MEMBANDINGKAN dua gambar:
    - Gambar referensi (terwatermark asli)
    - Gambar yang diserang

  Sehingga tidak ada asumsi tentang orientasi anatomis gambar.

Untuk training model STN penuh, diperlukan dataset pasangan
(original, attacked) dan waktu training ~2-3 jam dengan GPU.
Pendekatan ini memberikan hasil yang baik tanpa training.
"""
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from typing import Optional


def _phase_correlation(img1: np.ndarray, img2: np.ndarray) -> tuple:
    """
    Estimasi translasi (pergeseran) antara dua gambar menggunakan
    Phase Correlation di domain frekuensi.

    Return: (dx, dy) pergeseran dalam piksel
    """
    f1 = np.fft.fft2(img1.astype(np.float64))
    f2 = np.fft.fft2(img2.astype(np.float64))

    cross = f1 * np.conj(f2)
    denom = np.abs(cross) + 1e-10
    r     = cross / denom

    result = np.fft.ifft2(r).real
    idx    = np.unravel_index(np.argmax(result), result.shape)

    dy = idx[0] if idx[0] < img1.shape[0] // 2 else idx[0] - img1.shape[0]
    dx = idx[1] if idx[1] < img1.shape[1] // 2 else idx[1] - img1.shape[1]
    return float(dx), float(dy)


def _log_polar_transform(image: np.ndarray) -> np.ndarray:
    """
    Transformasi log-polar — mengubah rotasi dan scaling menjadi
    translasi di domain log-polar.
    """
    h, w   = image.shape
    center = (w // 2, h // 2)
    max_r  = np.sqrt(center[0]**2 + center[1]**2)

    flags = cv2.WARP_POLAR_LOG + cv2.WARP_FILL_OUTLIERS
    lp = cv2.warpPolar(
        image.astype(np.float32),
        (w, h),
        center,
        max_r,
        flags
    )
    return lp


def estimate_geometric_params(reference: np.ndarray,
                               attacked: np.ndarray) -> dict:
    """
    Estimasi parameter transformasi geometris yang dialami 'attacked'
    RELATIF terhadap 'reference'.

    Pendekatan:
      1. Log-Polar transform keduanya
      2. Phase correlation di log-polar domain → estimasi rotasi & skala
      3. Phase correlation di spatial domain → estimasi translasi

    Return:
      dict: {angle, scale, dx, dy}
    """
    # Normalize kedua gambar
    def norm(img):
        img = img.astype(np.float64)
        mn, mx = img.min(), img.max()
        return (img - mn) / (mx - mn + 1e-10)

    ref_n = norm(reference)
    atk_n = norm(attacked)

    # --- Estimasi rotasi dan scaling via log-polar ---
    lp_ref = _log_polar_transform((ref_n * 255).astype(np.uint8))
    lp_atk = _log_polar_transform((atk_n * 255).astype(np.uint8))

    dx_lp, dy_lp = _phase_correlation(lp_ref, lp_atk)

    # dy_lp → pergeseran angular → sudut rotasi
    angle = dy_lp / reference.shape[0] * 360.0

    # dx_lp → pergeseran log-radial → faktor skala
    log_base = np.sqrt(reference.shape[0]**2 + reference.shape[1]**2) / 2
    scale    = np.exp(dx_lp * np.log(log_base) / reference.shape[1])
    scale    = float(np.clip(scale, 0.1, 5.0))

    # --- Estimasi translasi di spatial domain ---
    dx, dy = _phase_correlation(reference, attacked)

    return {
        'angle': float(angle),
        'scale': float(scale),
        'dx'   : float(dx),
        'dy'   : float(dy),
    }


def correct(attacked: np.ndarray,
            reference: Optional[np.ndarray] = None,
            use_pytorch: bool = True) -> tuple:
    """
    Koreksi distorsi geometris pada citra yang diserang.

    Jika reference tersedia:
      Estimasi parameter transformasi secara RELATIF (benar)
    Jika tidak:
      Kembalikan gambar apa adanya (tidak bisa estimasi tanpa referensi)

    Parameter:
      attacked   : citra yang sudah diserang
      reference  : citra terwatermark asli (WAJIB untuk estimasi akurat)
      use_pytorch: True = gunakan grid_sample PyTorch

    Return:
      corrected : citra yang sudah dikoreksi
      info      : dict parameter yang diestimasi
    """
    h, w = attacked.shape[:2]

    if reference is None:
        return attacked.copy(), {
            'angle': 0.0, 'scale': 1.0,
            'dx': 0.0, 'dy': 0.0,
            'note': 'tidak ada referensi — tidak dikoreksi',
            'method': 'none'
        }

    # Estimasi parameter transformasi
    params = estimate_geometric_params(reference, attacked)
    angle  = params['angle']
    scale  = params['scale']
    dx     = params['dx']
    dy     = params['dy']

    info = {
        'angle' : angle,
        'scale' : scale,
        'dx'    : dx,
        'dy'    : dy,
        'method': 'phase_correlation+log_polar'
    }

    # Threshold: hanya koreksi jika ada perubahan signifikan
    perlu_rotasi = abs(angle) > 3.0
    perlu_skala  = abs(scale - 1.0) > 0.03
    perlu_trans  = abs(dx) > 2.0 or abs(dy) > 2.0

    if not (perlu_rotasi or perlu_skala or perlu_trans):
        info['note'] = 'tidak ada distorsi signifikan terdeteksi'
        return attacked.copy(), info

    if use_pytorch:
        # Bangun matriks affine untuk koreksi
        rad   = np.radians(-angle)
        inv_s = 1.0 / scale if scale > 0 else 1.0

        cos_a = np.cos(rad) * inv_s
        sin_a = np.sin(rad) * inv_s

        # Normalisasi translasi ke range [-1, 1]
        tx = -dx / (w / 2.0) if perlu_trans else 0.0
        ty = -dy / (h / 2.0) if perlu_trans else 0.0

        theta = torch.tensor(
            [[[cos_a, -sin_a, tx],
              [sin_a,  cos_a, ty]]],
            dtype=torch.float32
        )

        t = torch.from_numpy(
            attacked.astype(np.float32) / 255.0
        ).unsqueeze(0).unsqueeze(0)

        grid = F.affine_grid(theta, t.size(), align_corners=False)
        out  = F.grid_sample(t, grid, mode='bilinear',
                              padding_mode='reflection',
                              align_corners=False)
        corrected = (out.squeeze().numpy() * 255).clip(0, 255).astype(np.uint8)
    else:
        M = cv2.getRotationMatrix2D(
            (w // 2, h // 2), -angle, 1.0 / scale
        )
        if perlu_trans:
            M[0, 2] -= dx
            M[1, 2] -= dy
        corrected = cv2.warpAffine(attacked, M, (w, h),
                                    borderMode=cv2.BORDER_REFLECT)

    info['note'] = (
        f"koreksi: rotasi={angle:.1f}° skala={scale:.3f} "
        f"tx={dx:.1f}px ty={dy:.1f}px"
    )
    return corrected, info
