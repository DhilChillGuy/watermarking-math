"""
debug.py — Script diagnostik pipeline watermarking
Jalankan: python debug.py

Script ini menguji setiap tahap satu per satu untuk
menemukan di mana tepatnya pipeline rusak.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import cv2

print("="*55)
print("  DEBUG PIPELINE WATERMARKING")
print("="*55)

# ── Buat citra uji sederhana ─────────────────────────────────
# Pakai citra 192x192 dengan nilai konstan agar mudah dilacak
img = np.zeros((192, 192), dtype=np.uint8)
cv2.circle(img, (96, 96), 80, 200, -1)
cv2.circle(img, (96, 96), 60, 150, -1)
img_asli = img.copy()

print(f"\n[CITRA] shape={img.shape}, min={img.min()}, max={img.max()}")

# ── Test 1: FDCT dan Inverse ─────────────────────────────────
print("\n" + "-"*40)
print("TEST 1: FDCT → Inverse FDCT")
from fdct import apply_fdct, apply_ifdct, get_low_freq, put_low_freq

dct_img  = apply_fdct(img)
rec_img  = apply_ifdct(dct_img).astype(np.uint8)
err_fdct = np.mean(np.abs(img.astype(float) - rec_img.astype(float)))
print(f"  Error rekonstruksi FDCT: {err_fdct:.6f}")
print(f"  Status: {'✓ OK' if err_fdct < 1.0 else '✗ MASALAH - error terlalu besar'}")

# ── Test 2: Low freq coefficients ───────────────────────────
print("\n" + "-"*40)
print("TEST 2: Koefisien frekuensi rendah")
lf = get_low_freq(dct_img)
print(f"  Jumlah blok    : {len(lf)}")
print(f"  Shape per blok : {lf[0].shape}")
print(f"  Nilai sampel blok[0]:\n{lf[0].round(3)}")

# ── Test 3: Mellin ───────────────────────────────────────────
print("\n" + "-"*40)
print("TEST 3: Mellin → Inverse Mellin")
from mellin import mellin, imellin

mel     = mellin(lf)
inv_mel = imellin(mel)
err_mel = np.mean(np.abs(lf - inv_mel))
print(f"  Error rekonstruksi Mellin: {err_mel:.8f}")
print(f"  Status: {'✓ OK' if err_mel < 0.001 else '✗ MASALAH'}")

# ── Test 4: Schur embed dan extract ─────────────────────────
print("\n" + "-"*40)
print("TEST 4: Schur embed → extract (ini yang paling kritis)")
from schur import embed_bits, extract_bits

# Buat watermark sederhana: 0,1,0,1,...
bits_test = np.array([i % 2 for i in range(len(lf))], dtype=int)
alpha     = 0.1

mel_mod, diag_orig, active_idx, n_embed = embed_bits(mel, bits_test, alpha)

# Ekstrak kembali
bits_ext = extract_bits(diag_orig, mel_mod, active_idx, n_embed, alpha)

# Hitung akurasi
n_cmp = min(len(bits_test), len(bits_ext))
bits_test_cmp = bits_test[:n_cmp]
bits_ext_cmp  = bits_ext[:n_cmp]
cocok    = np.sum(bits_test_cmp == bits_ext_cmp)
n_cmp = min(len(bits_test), len(bits_ext))
bits_test_cmp = bits_test[:n_cmp]
bits_ext_cmp  = bits_ext[:n_cmp]
cocok    = np.sum(bits_test_cmp == bits_ext_cmp)
akurasi  = cocok / n_cmp * 100
print(f"  Bits disisipkan  : {bits_test[:10]} ...")
print(f"  Bits terekstrak  : {bits_ext[:10]} ...")
print(f"  Akurasi          : {cocok}/{len(bits_test)} = {akurasi:.1f}%")
print(f"  Status: {'✓ OK' if akurasi > 90 else '✗ MASALAH - akurasi rendah'}")

# ── Test 5: Pipeline lengkap ─────────────────────────────────
print("\n" + "-"*40)
print("TEST 5: Pipeline lengkap embed → extract")
from watermark_core import text_to_bits, bits_to_text, do_embed, do_extract

wm_text  = "TEST|2025|RS|DR"
n_bits   = 256
bits_wm  = text_to_bits(wm_text, n_bits)

print(f"  Watermark       : '{wm_text}'")
print(f"  Bits (16 pertama): {bits_wm[:16]}")

# Embed
wm_img, key = do_embed(img_asli, bits_wm, alpha=0.1)

from metrics import psnr, ssim, ncc, ber
p = psnr(img_asli, wm_img)
s = ssim(img_asli, wm_img)
print(f"\n  PSNR            : {p:.4f} dB")
print(f"  SSIM            : {s:.4f}")
print(f"  Kunci berisi    : {list(key.keys())}")

# Verifikasi diag_orig tersimpan
if 'diag_orig' in key:
    print(f"  diag_orig      : dict dengan {len(key['diag_orig'])} blok aktif")
    print(f"  ✓ diag_orig tersimpan di key")
else:
    print(f"  ✗ MASALAH: diag_orig TIDAK ada di key!")
    print(f"    Isi key: {list(key.keys())}")

# Extract
bits_out = do_extract(wm_img, key)
text_out = bits_to_text(bits_out)

n = hitung_ncc = ncc(bits_wm[:key['n_bits']], bits_out)
b = hitung_ber = ber(bits_wm[:key['n_bits']], bits_out)

print(f"\n  Watermark asli      : '{wm_text}'")
print(f"  Watermark terekstrak: '{text_out[:len(wm_text)]}'")
print(f"  NCC     : {n:.4f}  (target: > 0.85)")
print(f"  BER     : {b:.4f}  (target: < 0.15)")

if n > 0.85:
    print(f"\n  ✓ PIPELINE BERFUNGSI DENGAN BAIK")
elif n > 0.5:
    print(f"\n  ⚠ PIPELINE SEBAGIAN BEKERJA - perlu tuning alpha")
else:
    print(f"\n  ✗ PIPELINE MASIH ADA BUG")
    print(f"    Kemungkinan: fungsi do_extract tidak pakai diag_orig")

# ── Test 6: Cek isi key ──────────────────────────────────────
print("\n" + "-"*40)
print("TEST 6: Verifikasi isi file key")
print(f"  Key berisi field-field berikut:")
for k, v in key.items():
    if isinstance(v, np.ndarray):
        print(f"    '{k}' : numpy array shape={v.shape} dtype={v.dtype}")
    elif isinstance(v, str):
        print(f"    '{k}' : string = '{v}'")
    else:
        print(f"    '{k}' : {type(v).__name__} = {v}")

print("\n" + "="*55)
print("  DEBUG SELESAI")
print("="*55)
print("""
Kirim output di atas ke Claude untuk analisis.
Perhatikan khususnya:
  - TEST 4: akurasi Schur
  - TEST 5: NCC pipeline lengkap
  - TEST 6: apakah 'diag_orig' ada di key
""")
