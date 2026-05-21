"""
embed.py — Program 1: Embedding Watermark
==========================================
Jalankan: python embed.py

Yang dilakukan program ini:
  1. Kamu pilih foto MRI dari folder input/
  2. Kamu ketik teks watermark (ID pasien, timestamp, dll)
  3. Program menyisipkan watermark ke foto
  4. Hasil disimpan di output/watermarked/
  5. File kunci (key) juga disimpan — JANGAN DIHAPUS, dibutuhkan saat ekstraksi

Sebelum menjalankan:
  → Taruh minimal 1 foto MRI (.jpg / .png) di folder input/
"""

import sys, os, cv2, numpy as np, datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from watermark_core import text_to_bits, load_image, do_embed, bits_to_text
from metrics import psnr, ssim
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt


INPUT_DIR  = "input"
OUTPUT_DIR = "output/watermarked"


# ─────────────────────────────────────────────────────────────
# LANGKAH 1: Pilih foto input
# ─────────────────────────────────────────────────────────────

def pilih_foto() -> tuple:
    """
    Tampilkan daftar foto di folder input/ dan minta user memilih.
    WAJIB ada foto — program berhenti jika folder kosong.
    """
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)

    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.dcm')
    files = sorted([f for f in os.listdir(INPUT_DIR)
                    if f.lower().endswith(exts)])

    if not files:
        print("\n  [ERROR] Folder input/ kosong!")
        print(f"  Taruh foto MRI (.jpg atau .png) di folder '{INPUT_DIR}/'")
        print("  lalu jalankan program ini lagi.\n")
        sys.exit(1)

    print("\n" + "="*55)
    print("  LANGKAH 1 — Pilih foto MRI")
    print("="*55)
    print(f"\n  Foto yang tersedia di folder {INPUT_DIR}/:\n")
    for i, f in enumerate(files):
        path = os.path.join(INPUT_DIR, f)
        img  = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        size = f"{img.shape[1]}×{img.shape[0]}" if img is not None else "?"
        print(f"    [{i+1}] {f}  ({size} piksel)")

    print()
    while True:
        try:
            jawab = input("  Nomor foto yang dipilih: ").strip()
            idx   = int(jawab) - 1
            if 0 <= idx < len(files):
                break
            print(f"  Masukkan angka 1 sampai {len(files)}.")
        except ValueError:
            print("  Masukkan angka, bukan teks.")

    path  = os.path.join(INPUT_DIR, files[idx])
    image = load_image(path, size=(192, 192))
    name  = os.path.splitext(files[idx])[0]

    print(f"\n  ✓ Foto dipilih   : {files[idx]}")
    print(f"  ✓ Ukuran (resize): {image.shape[1]}×{image.shape[0]} piksel")
    return image, name, path


# ─────────────────────────────────────────────────────────────
# LANGKAH 2: Input data watermark
# ─────────────────────────────────────────────────────────────

def input_watermark() -> tuple:
    """
    Minta user mengetik data watermark.
    Sesuai jurnal: watermark berisi ID pasien, timestamp,
    hash integritas, dan info institusi.

    Kita sederhanakan: user ketik 4 field, lalu digabung.
    """
    print("\n" + "="*55)
    print("  LANGKAH 2 — Input data watermark")
    print("="*55)
    print("""
  Watermark adalah data yang akan "disembunyikan" ke dalam foto.
  Sesuai jurnal, watermark terdiri dari:
    - ID pasien
    - Tanggal pemeriksaan
    - Nama institusi
    - Kode dokter

  Data ini nanti bisa diekstrak kembali untuk memverifikasi
  keaslian foto saat diterima oleh pihak lain.
    """)

    id_pasien   = input("  ID Pasien         : ").strip()
    tanggal     = input("  Tanggal (mis. 2025-05-13): ").strip()
    institusi   = input("  Nama Institusi    : ").strip()
    kode_dokter = input("  Kode Dokter       : ").strip()

    # Validasi — tidak boleh ada yang kosong
    fields = [id_pasien, tanggal, institusi, kode_dokter]
    labels = ["ID Pasien", "Tanggal", "Nama Institusi", "Kode Dokter"]
    for label, val in zip(labels, fields):
        if not val:
            print(f"\n  [ERROR] {label} tidak boleh kosong!")
            sys.exit(1)

    # Gabungkan menjadi satu string watermark
    watermark_text = f"{id_pasien}|{tanggal}|{institusi}|{kode_dokter}"

    print(f"\n  ✓ Teks watermark yang akan disisipkan:")
    print(f"    '{watermark_text}'")
    print(f"    ({len(watermark_text)} karakter = {len(watermark_text)*8} bit minimal)")

    return watermark_text


# ─────────────────────────────────────────────────────────────
# LANGKAH 3: Proses embedding
# ─────────────────────────────────────────────────────────────

def proses_embedding(image: np.ndarray, watermark_text: str) -> tuple:
    """
    Jalankan pipeline embedding:
      FDCT → Mellin → Schur → embed → inverse → simpan

    Return:
      wm_image : citra terwatermark
      key      : dict kunci untuk ekstraksi
      bits     : bit watermark yang disisipkan
    """
    print("\n" + "="*55)
    print("  LANGKAH 3 — Proses Embedding")
    print("="*55)

    # Konversi teks ke bit
    n_bits = 256
    bits   = text_to_bits(watermark_text, n_bits)

    print(f"\n  Menjalankan pipeline FDCT → Mellin → Schur...")
    print(f"  Jumlah bit yang disisipkan : {n_bits}")
    print(f"  Alpha (faktor modulasi)    : 0.1  (sesuai jurnal)")

    wm_image, key = do_embed(image, bits, alpha=0.1)

    # Tambahkan teks asli ke key (untuk verifikasi saat ekstraksi)
    key['watermark_text'] = watermark_text
    key['bits_asli']      = bits

    # Hitung metrik kualitas
    p = psnr(image, wm_image)
    s = ssim(image, wm_image)

    print(f"\n  Hasil embedding:")
    print(f"  ┌──────────────────────────────────────────┐")
    print(f"  │  PSNR  : {p:6.2f} dB  (jurnal: 39.38 dB) │")
    print(f"  │  SSIM  : {s:.4f}    (jurnal: 0.9998)   │")
    print(f"  │  Bits  : {key['n_bits']} bit berhasil disisipkan │")
    print(f"  └──────────────────────────────────────────┘")

    if p >= 35:
        print(f"\n  ✓ PSNR {p:.2f} dB → perubahan visual TIDAK terlihat mata")
    else:
        print(f"\n  ⚠ PSNR {p:.2f} dB → ada sedikit perubahan visual")

    return wm_image, key, bits


# ─────────────────────────────────────────────────────────────
# LANGKAH 4: Simpan hasil
# ─────────────────────────────────────────────────────────────

def simpan_hasil(image_asli: np.ndarray,
                 wm_image: np.ndarray,
                 key: dict,
                 image_name: str):
    """
    Simpan ke output/watermarked/:
      - Foto terwatermark (.png)
      - File kunci (.npy)   ← JANGAN DIHAPUS
      - Gambar perbandingan (.png)
    """
    print("\n" + "="*55)
    print("  LANGKAH 4 — Menyimpan Hasil")
    print("="*55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{image_name}_{ts}"

    # Simpan foto terwatermark
    path_wm = os.path.join(OUTPUT_DIR, f"{base}_watermarked.png")
    cv2.imwrite(path_wm, wm_image)
    print(f"\n  ✓ Foto terwatermark : {path_wm}")

    # Simpan file kunci
    path_key = os.path.join(OUTPUT_DIR, f"{base}_key.npy")
    np.save(path_key, key, allow_pickle=True)
    print(f"  ✓ File kunci        : {path_key}")
    print(f"    → SIMPAN file ini! Dibutuhkan saat ekstraksi.")

    # Simpan gambar perbandingan
    path_cmp = os.path.join(OUTPUT_DIR, f"{base}_perbandingan.png")
    _buat_perbandingan(image_asli, wm_image, path_cmp)
    print(f"  ✓ Perbandingan      : {path_cmp}")
    print(f"    → Buka file ini untuk melihat perbedaan sebelum/sesudah.")

    return path_wm, path_key


def _buat_perbandingan(asli, wm, save_path):
    """Gambar 3 panel: asli | terwatermark | perbedaan ×20."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('#1a1a2e')

    titles = [
        ('FOTO ASLI\n(sebelum watermark)', 'white', 'gray'),
        (f'SETELAH WATERMARK\n(tampak sama)', '#4ade80', 'gray'),
        ('PERBEDAAN ×20\n(diperbesar agar terlihat)', '#fbbf24', 'hot'),
    ]
    images = [
        asli,
        wm,
        np.clip(np.abs(asli.astype(float) - wm.astype(float)) * 20, 0, 255).astype(np.uint8),
    ]

    for ax, img, (title, color, cmap) in zip(axes, images, titles):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(title, color=color, fontsize=11, pad=8)
        ax.axis('off')
        ax.set_facecolor('#1a1a2e')

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  PROGRAM 1: EMBEDDING WATERMARK")
    print("  Implementasi jurnal: FDCT + Mellin + Schur")
    print("="*55)

    image, name, path = pilih_foto()
    wm_text           = input_watermark()
    wm_image, key, _  = proses_embedding(image, wm_text)
    path_wm, path_key = simpan_hasil(image, wm_image, key, name)

    print("\n" + "="*55)
    print("  SELESAI")
    print("="*55)
    print(f"""
  Langkah selanjutnya:

  [Opsional] Simulasikan serangan:
    → Jalankan: python attack.py
    → Input   : {path_wm}

  [Wajib] Ekstraksi watermark:
    → Jalankan: python extract.py
    → Input foto : {path_wm}
    → Input kunci: {path_key}
    """)
