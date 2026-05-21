"""
extract.py — Program 3: Ekstraksi Watermark
============================================
Jalankan: python extract.py

Yang dilakukan program ini:
  1. Kamu pilih foto yang ingin diekstrak watermark-nya
     (bisa foto terwatermark langsung, atau foto yang sudah diserang)
  2. Kamu pilih file kunci (.npy) yang disimpan saat embedding
  3. Program mengekstrak watermark DUA kali:
       - Tanpa STN  : cara jurnal asli
       - Dengan STN : kontribusimu (koreksi geometri dulu)
  4. Hasil dibandingkan — NCC mana yang lebih tinggi?

Inilah yang menjadi TABEL UTAMA di jurnalmu:
  | Foto            | NCC tanpa STN | NCC + STN | Peningkatan |
  |-----------------|---------------|-----------|-------------|
  | rotasi_30deg    | 0.9452        | 0.97xx    | +0.0x       |

Jalankan SETELAH embed.py (dan opsional attack.py).
"""

import sys, os, cv2, numpy as np, datetime, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from watermark_core import do_extract, bits_to_text
from stn_module     import correct as stn_correct
from metrics        import ncc as hitung_ncc, ber as hitung_ber

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt


OUTPUT_DIR = "output/extracted"


# ─────────────────────────────────────────────────────────────
# LANGKAH 1: Pilih foto yang akan diekstrak
# ─────────────────────────────────────────────────────────────

def pilih_foto() -> tuple:
    """
    Tampilkan daftar foto dari output/watermarked/ dan output/attacked/.
    User memilih foto mana yang ingin diekstrak watermark-nya.
    """
    # Kumpulkan semua kandidat foto
    kandidat = []

    folder_wm  = "output/watermarked"
    folder_atk = "output/attacked"

    if os.path.exists(folder_wm):
        for f in sorted(os.listdir(folder_wm)):
            if f.endswith("_watermarked.png"):
                kandidat.append(("terwatermark", os.path.join(folder_wm, f), f))

    if os.path.exists(folder_atk):
        for f in sorted(os.listdir(folder_atk)):
            if f.endswith(".png") and "grid" not in f:
                kandidat.append(("diserang", os.path.join(folder_atk, f), f))

    if not kandidat:
        print("\n  [ERROR] Tidak ada foto untuk diekstrak.")
        print("  Jalankan embed.py terlebih dahulu.")
        print("  (Opsional) Jalankan attack.py untuk foto yang sudah diserang.\n")
        sys.exit(1)

    print("\n" + "="*55)
    print("  LANGKAH 1 — Pilih foto untuk diekstrak")
    print("="*55)
    print(f"\n  {'No.':<5} {'Status':<14} Nama File")
    print(f"  {'-'*60}")
    for i, (status, path, fname) in enumerate(kandidat):
        label = "[terwatermark]" if status == "terwatermark" else "[diserang]    "
        print(f"  [{i+1:<3}] {label} {fname}")

    print()
    while True:
        try:
            jawab = input("  Nomor foto yang dipilih: ").strip()
            idx   = int(jawab) - 1
            if 0 <= idx < len(kandidat):
                break
            print(f"  Masukkan angka 1 sampai {len(kandidat)}.")
        except ValueError:
            print("  Masukkan angka.")

    status, path, fname = kandidat[idx]
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"\n  [ERROR] Gagal membaca: {path}")
        sys.exit(1)

    print(f"\n  ✓ Foto dipilih : {fname}")
    print(f"  ✓ Status       : {status}")
    print(f"  ✓ Ukuran       : {image.shape[1]}×{image.shape[0]} piksel")
    return image, fname, status, path


# ─────────────────────────────────────────────────────────────
# LANGKAH 2: Pilih file kunci
# ─────────────────────────────────────────────────────────────

def pilih_kunci() -> tuple:
    """
    Tampilkan daftar file kunci (.npy) di output/watermarked/.
    File kunci berisi koefisien asli dan parameter yang dibutuhkan
    untuk membalik proses embedding.
    """
    folder = "output/watermarked"
    if not os.path.exists(folder):
        print(f"\n  [ERROR] Folder {folder}/ tidak ditemukan.")
        sys.exit(1)

    files = sorted([f for f in os.listdir(folder) if f.endswith("_key.npy")])

    if not files:
        print(f"\n  [ERROR] Tidak ada file kunci di {folder}/")
        print("  Jalankan embed.py terlebih dahulu.\n")
        sys.exit(1)

    print("\n" + "="*55)
    print("  LANGKAH 2 — Pilih file kunci")
    print("="*55)
    print("""
  File kunci disimpan saat proses embedding (embed.py).
  Kunci ini berisi koefisien asli yang dibutuhkan untuk
  membalik proses dan membaca kembali watermark yang tersembunyi.
    """)
    print(f"  File kunci yang tersedia:\n")
    for i, f in enumerate(files):
        print(f"    [{i+1}] {f}")

    print()
    while True:
        try:
            jawab = input("  Nomor kunci yang dipilih: ").strip()
            idx   = int(jawab) - 1
            if 0 <= idx < len(files):
                break
            print(f"  Masukkan angka 1 sampai {len(files)}.")
        except ValueError:
            print("  Masukkan angka.")

    path = os.path.join(folder, files[idx])
    key  = np.load(path, allow_pickle=True).item()

    print(f"\n  ✓ Kunci dipilih  : {files[idx]}")
    print(f"  ✓ Watermark asli : '{key.get('watermark_text', '?')}'")
    print(f"  ✓ Jumlah bit     : {key.get('n_bits', '?')}")
    return key, files[idx]


# ─────────────────────────────────────────────────────────────
# LANGKAH 3: Ekstraksi — dua skenario
# ─────────────────────────────────────────────────────────────

def proses_ekstraksi(foto: np.ndarray,
                     fname: str,
                     status: str,
                     key: dict) -> dict:
    """
    Ekstraksi watermark dalam dua skenario:

    Skenario A — Tanpa STN (replikasi jurnal asli):
      Langsung jalankan pipeline ekstraksi pada foto yang diserang.
      Hasilnya = baseline, sama dengan Tabel 5 di jurnal.

    Skenario B — Dengan STN (kontribusimu):
      STN koreksi geometri foto terlebih dahulu.
      Baru jalankan pipeline ekstraksi.
      Hasilnya seharusnya lebih baik untuk serangan geometris.

    NCC Skenario B − NCC Skenario A = bukti kontribusi STN.
    """
    print("\n" + "="*55)
    print("  LANGKAH 3 — Proses Ekstraksi")
    print("="*55)

    wm_text_asli = key.get('watermark_text', '')
    bits_asli    = key.get('bits_asli', None)
    n_bits       = key.get('n_bits', 256)

    # Ambil foto terwatermark asli sebagai referensi STN
    # (untuk estimasi skala saat koreksi)
    ref_path = None
    folder_wm = "output/watermarked"
    if os.path.exists(folder_wm):
        wm_files = [f for f in os.listdir(folder_wm)
                    if f.endswith("_watermarked.png")]
        if wm_files:
            ref_path = os.path.join(folder_wm, wm_files[0])

    ref_image = None
    if ref_path and os.path.exists(ref_path):
        ref_image = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)

    # ── Skenario A: Tanpa STN ────────────────────────────────
    print("\n  [Skenario A] Tanpa STN — cara jurnal asli")
    print("  Langsung ekstrak tanpa koreksi geometri...\n")

    # Tentukan apakah foto sudah diserang atau belum
    is_attacked = (status == 'diserang')

    # Ekstraksi selalu dari foto PNG — cara yang benar secara implementasi
    bits_a = do_extract(foto, key)
    text_a    = bits_to_text(bits_a)

    if bits_asli is not None:
        ncc_a = hitung_ncc(bits_asli[:n_bits], bits_a[:n_bits])
        ber_a = hitung_ber(bits_asli[:n_bits], bits_a[:n_bits])
    else:
        ncc_a, ber_a = 0.0, 1.0

    print(f"  Watermark asli      : '{wm_text_asli}'")
    print(f"  Watermark terekstrak: '{text_a[:len(wm_text_asli)]}'")
    print(f"  NCC : {ncc_a:.4f}   BER : {ber_a:.4f}")
    if ncc_a >= 0.85:
        print(f"  Status: ✓ BERHASIL (NCC ≥ 0.85)")
    else:
        print(f"  Status: ✗ GAGAL (NCC < 0.85 — watermark rusak)")

    # ── Skenario B: Dengan STN ───────────────────────────────
    print("\n  [Skenario B] Dengan STN — kontribusimu")
    print("  STN mengoreksi distorsi geometri dulu...\n")

    # STN HANYA dijalankan jika foto sudah diserang
    # Pada foto yang belum diserang, STN tidak diperlukan
    if is_attacked and ref_image is not None:
        print("  Mendeteksi dan mengoreksi distorsi geometri...")
        foto_koreksi, stn_info = stn_correct(foto, reference=ref_image,
                                              use_pytorch=True)
    elif not is_attacked:
        # Foto belum diserang: ekstraksi langsung, STN dilewati
        foto_koreksi = foto.copy()
        stn_info = {
            'angle' : 0.0, 'scale': 1.0, 'dx': 0.0, 'dy': 0.0,
            'note'  : 'foto belum diserang — STN dilewati',
            'method': 'none'
        }
    else:
        # Diserang tapi tidak ada referensi
        foto_koreksi = foto.copy()
        stn_info = {
            'angle' : 0.0, 'scale': 1.0, 'dx': 0.0, 'dy': 0.0,
            'note'  : 'tidak ada foto referensi — STN dilewati',
            'method': 'none'
        }

    print(f"  STN estimasi rotasi : {stn_info.get('angle', 0):.2f}°")
    print(f"  STN estimasi skala  : {stn_info.get('scale', 1):.3f}")
    print(f"  Metode STN          : {stn_info.get('method', '-')}")
    print(f"  Catatan             : {stn_info.get('note', '-')}")

    bits_b = do_extract(foto_koreksi, key)
    text_b = bits_to_text(bits_b)

    if bits_asli is not None:
        ncc_b = hitung_ncc(bits_asli[:n_bits], bits_b[:n_bits])
        ber_b = hitung_ber(bits_asli[:n_bits], bits_b[:n_bits])
    else:
        ncc_b, ber_b = 0.0, 1.0

    print(f"\n  Watermark asli      : '{wm_text_asli}'")
    print(f"  Watermark terekstrak: '{text_b[:len(wm_text_asli)]}'")
    print(f"  NCC : {ncc_b:.4f}   BER : {ber_b:.4f}")
    if ncc_b >= 0.85:
        print(f"  Status: ✓ BERHASIL (NCC ≥ 0.85)")
    else:
        print(f"  Status: ✗ GAGAL (NCC < 0.85)")

    # ── Perbandingan ─────────────────────────────────────────
    delta = ncc_b - ncc_a
    print(f"\n  {'─'*45}")
    print(f"  Perbandingan NCC:")
    print(f"    Tanpa STN (jurnal) : {ncc_a:.4f}")
    print(f"    Dengan STN         : {ncc_b:.4f}")
    print(f"    Selisih            : {delta:+.4f}  ", end="")
    if delta > 0.005:
        print("→ STN meningkatkan NCC ✓")
    elif delta < -0.005:
        print("→ STN menurunkan NCC (perlu investigasi)")
    else:
        print("→ Tidak ada perbedaan signifikan")
    print(f"  {'─'*45}")

    return {
        'fname'      : fname,
        'status'     : status,
        'ncc_tanpa'  : ncc_a,
        'ber_tanpa'  : ber_a,
        'text_tanpa' : text_a,
        'ncc_stn'    : ncc_b,
        'ber_stn'    : ber_b,
        'text_stn'   : text_b,
        'delta'      : delta,
        'foto_asli'  : foto,
        'foto_koreksi': foto_koreksi,
        'stn_info'   : stn_info,
    }


# ─────────────────────────────────────────────────────────────
# LANGKAH 4: Simpan hasil
# ─────────────────────────────────────────────────────────────

def simpan_hasil(hasil: dict, key_fname: str):
    """
    Simpan ke output/extracted/:
      - Gambar perbandingan visual
      - Baris di file CSV kumulatif (tabel jurnal)
    """
    print("\n" + "="*55)
    print("  LANGKAH 4 — Menyimpan Hasil")
    print("="*55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = hasil['fname'].replace(".png", "")

    # Gambar perbandingan: foto asli | foto terkoreksi STN
    path_viz = os.path.join(OUTPUT_DIR, f"{base}_{ts}_hasil.png")
    _buat_visualisasi(hasil, path_viz)
    print(f"\n  ✓ Visualisasi  : {path_viz}")

    # CSV kumulatif — setiap kali extract.py dijalankan, baris baru ditambah
    path_csv = os.path.join(OUTPUT_DIR, "tabel_hasil_ncc.csv")
    _tambah_ke_csv(hasil, key_fname, path_csv)
    print(f"  ✓ Tabel NCC    : {path_csv}")
    print(f"    → Buka di Excel/Sheets — ini tabel utama jurnalmu")


def _buat_visualisasi(hasil: dict, save_path: str):
    """Gambar 3 panel: foto input | foto terkoreksi STN | info NCC."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('#1a1a2e')

    # Panel 1: foto yang diekstrak
    axes[0].imshow(hasil['foto_asli'], cmap='gray', vmin=0, vmax=255)
    axes[0].set_title(f"FOTO INPUT\n({hasil['status']})",
                      color='white', fontsize=11)
    axes[0].axis('off')
    axes[0].set_facecolor('#1a1a2e')

    # Panel 2: foto setelah koreksi STN
    axes[1].imshow(hasil['foto_koreksi'], cmap='gray', vmin=0, vmax=255)
    axes[1].set_title(
        f"SETELAH KOREKSI STN\nrotasi={hasil['stn_info']['angle']:.1f}°  "
        f"skala={hasil['stn_info']['scale']:.2f}",
        color='#a78bfa', fontsize=11
    )
    axes[1].axis('off')
    axes[1].set_facecolor('#1a1a2e')

    # Panel 3: tabel NCC
    axes[2].axis('off')
    axes[2].set_facecolor('#1a1a2e')
    info_text = (
        f"HASIL EKSTRAKSI\n\n"
        f"Tanpa STN (jurnal):\n"
        f"  NCC = {hasil['ncc_tanpa']:.4f}\n"
        f"  BER = {hasil['ber_tanpa']:.4f}\n\n"
        f"Dengan STN (kontribusi):\n"
        f"  NCC = {hasil['ncc_stn']:.4f}\n"
        f"  BER = {hasil['ber_stn']:.4f}\n\n"
        f"Peningkatan NCC:\n"
        f"  {hasil['delta']:+.4f}"
    )
    axes[2].text(0.1, 0.5, info_text,
                 transform=axes[2].transAxes,
                 color='white', fontsize=12,
                 verticalalignment='center',
                 fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='#2d2d4e',
                           alpha=0.8, edgecolor='#444466'))

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()


def _tambah_ke_csv(hasil: dict, key_fname: str, path_csv: str):
    """
    Tambahkan satu baris ke CSV kumulatif.
    File CSV ini terus bertambah setiap kali extract.py dijalankan,
    sehingga kamu bisa kumpulkan hasil dari banyak foto dan serangan
    dalam satu tabel untuk jurnal.
    """
    header = [
        'Timestamp', 'Foto', 'Status',
        'NCC tanpa STN', 'BER tanpa STN',
        'NCC + STN', 'BER + STN',
        'Peningkatan NCC', 'Keterangan'
    ]
    baris = {
        'Timestamp'       : datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'Foto'            : hasil['fname'],
        'Status'          : hasil['status'],
        'NCC tanpa STN'   : f"{hasil['ncc_tanpa']:.4f}",
        'BER tanpa STN'   : f"{hasil['ber_tanpa']:.4f}",
        'NCC + STN'       : f"{hasil['ncc_stn']:.4f}",
        'BER + STN'       : f"{hasil['ber_stn']:.4f}",
        'Peningkatan NCC' : f"{hasil['delta']:+.4f}",
        'Keterangan'      : (
            'STN membantu' if hasil['delta'] > 0.005 else
            'STN tidak signifikan' if abs(hasil['delta']) <= 0.005 else
            'STN menurunkan'
        ),
    }

    # Tulis header hanya jika file belum ada
    file_baru = not os.path.exists(path_csv)
    with open(path_csv, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if file_baru:
            writer.writeheader()
        writer.writerow(baris)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  PROGRAM 3: EKSTRAKSI WATERMARK")
    print("  Perbandingan: Tanpa STN vs Dengan STN")
    print("="*55)

    foto, fname, status, path = pilih_foto()
    key, key_fname            = pilih_kunci()
    hasil                     = proses_ekstraksi(foto, fname, status, key)
    simpan_hasil(hasil, key_fname)

    print("\n" + "="*55)
    print("  SELESAI")
    print("="*55)
    print(f"""
  Hasil tersimpan di: {OUTPUT_DIR}/

  Untuk mengumpulkan data lebih banyak:
  → Jalankan attack.py dengan serangan berbeda
  → Jalankan extract.py lagi pada foto hasil serangan
  → Semua hasil terakumulasi di: {OUTPUT_DIR}/tabel_hasil_ncc.csv
  → Buka CSV itu di Excel untuk tabel jurnalmu
    """)
