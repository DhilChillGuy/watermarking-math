"""
attack.py — Program 2: Simulasi Serangan Geometris
===================================================
Jalankan: python attack.py

Yang dilakukan program ini:
  1. Kamu pilih foto terwatermark dari output/watermarked/
  2. Kamu pilih jenis serangan geometris yang ingin disimulasikan
  3. Program menerapkan serangan tersebut
  4. Hasil disimpan di output/attacked/

Konteks penelitian:
  Serangan ini mensimulasikan kondisi yang mungkin terjadi
  saat foto MRI dikirim lewat jaringan — dirotasi, diperkecil,
  dipotong, dan sebagainya.
  Foto hasil serangan inilah yang akan diuji di extract.py
  untuk melihat apakah watermark masih bisa diekstrak.

Jalankan SETELAH embed.py.
"""

import sys, os, cv2, numpy as np, datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt


INPUT_DIR  = "output/watermarked"
OUTPUT_DIR = "output/attacked"


# ─────────────────────────────────────────────────────────────
# DAFTAR SERANGAN
# ─────────────────────────────────────────────────────────────

def rotasi(image: np.ndarray, sudut: float) -> np.ndarray:
    """Putar citra sebesar `sudut` derajat."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), sudut, 1.0)
    return cv2.warpAffine(image, M, (w, h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def scaling(image: np.ndarray, faktor: float) -> np.ndarray:
    """
    Perkecil/perbesar citra lalu kembalikan ke ukuran semula.
    Mensimulasikan proses thumbnail atau resize saat pengiriman.
    """
    h, w = image.shape[:2]
    nh, nw = max(1, int(h * faktor)), max(1, int(w * faktor))
    kecil = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(kecil, (w, h), interpolation=cv2.INTER_LINEAR)


def cropping(image: np.ndarray, rasio: float) -> np.ndarray:
    """
    Potong tepi citra sebesar `rasio` lalu kembalikan ke ukuran semula.
    Mensimulasikan proses crop saat tampil di viewer.
    """
    h, w = image.shape[:2]
    ch, cw = int(h * rasio / 2), int(w * rasio / 2)
    dipotong = image[ch:h-ch, cw:w-cw]
    return cv2.resize(dipotong, (w, h), interpolation=cv2.INTER_LINEAR)


def shearing(image: np.ndarray, faktor: float) -> np.ndarray:
    """Geser piksel secara horizontal (shear transform)."""
    h, w = image.shape[:2]
    M = np.float32([[1, faktor, 0], [0, 1, 0]])
    return cv2.warpAffine(image, M, (w, h),
                          borderMode=cv2.BORDER_REFLECT)


# Semua pilihan serangan yang tersedia
DAFTAR_SERANGAN = {
    # ── Serangan Rotasi ───────────────────────────────────────
    "1":  ("Rotasi 10°",   lambda img: rotasi(img, 10)),
    "2":  ("Rotasi 20°",   lambda img: rotasi(img, 20)),
    "3":  ("Rotasi 30°",   lambda img: rotasi(img, 30)),
    "4":  ("Rotasi 45°",   lambda img: rotasi(img, 45)),

    # ── Serangan Scaling ──────────────────────────────────────
    "5":  ("Scaling 0.75", lambda img: scaling(img, 0.75)),
    "6":  ("Scaling 0.5",  lambda img: scaling(img, 0.50)),
    "7":  ("Scaling 0.3",  lambda img: scaling(img, 0.30)),

    # ── Serangan Cropping ─────────────────────────────────────
    "8":  ("Cropping 10%", lambda img: cropping(img, 0.10)),
    "9":  ("Cropping 25%", lambda img: cropping(img, 0.25)),

    # ── Serangan Shearing ─────────────────────────────────────
    "10": ("Shearing 0.1", lambda img: shearing(img, 0.10)),
    "11": ("Shearing 0.2", lambda img: shearing(img, 0.20)),

    # ── Terapkan semua sekaligus ──────────────────────────────
    "ALL": ("Semua serangan", None),
}


# ─────────────────────────────────────────────────────────────
# LANGKAH 1: Pilih foto terwatermark
# ─────────────────────────────────────────────────────────────

def pilih_foto() -> tuple:
    """
    Tampilkan daftar foto di output/watermarked/ dan minta user memilih.
    Hanya file *_watermarked.png yang ditampilkan.
    """
    if not os.path.exists(INPUT_DIR):
        print(f"\n  [ERROR] Folder {INPUT_DIR}/ tidak ditemukan.")
        print("  Jalankan embed.py terlebih dahulu.\n")
        sys.exit(1)

    files = sorted([f for f in os.listdir(INPUT_DIR)
                    if f.endswith("_watermarked.png")])

    if not files:
        print(f"\n  [ERROR] Tidak ada foto terwatermark di {INPUT_DIR}/")
        print("  Jalankan embed.py terlebih dahulu.\n")
        sys.exit(1)

    print("\n" + "="*55)
    print("  LANGKAH 1 — Pilih foto terwatermark")
    print("="*55)
    print(f"\n  Foto terwatermark di {INPUT_DIR}/:\n")
    for i, f in enumerate(files):
        print(f"    [{i+1}] {f}")

    print()
    while True:
        try:
            jawab = input("  Nomor foto yang dipilih: ").strip()
            idx   = int(jawab) - 1
            if 0 <= idx < len(files):
                break
            print(f"  Masukkan angka 1 sampai {len(files)}.")
        except ValueError:
            print("  Masukkan angka.")

    path  = os.path.join(INPUT_DIR, files[idx])
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"\n  [ERROR] Gagal membaca: {path}")
        sys.exit(1)

    # Ambil nama dasar (tanpa _watermarked.png)
    base = files[idx].replace("_watermarked.png", "")

    print(f"\n  ✓ Foto dipilih : {files[idx]}")
    print(f"  ✓ Ukuran       : {image.shape[1]}×{image.shape[0]} piksel")
    return image, base, path


# ─────────────────────────────────────────────────────────────
# LANGKAH 2: Pilih jenis serangan
# ─────────────────────────────────────────────────────────────

def pilih_serangan() -> list:
    """
    Tampilkan menu serangan dan minta user memilih.
    Bisa pilih satu atau beberapa sekaligus.
    Ketik 'ALL' untuk menerapkan semua serangan.
    """
    print("\n" + "="*55)
    print("  LANGKAH 2 — Pilih jenis serangan")
    print("="*55)
    print("""
  Serangan adalah kondisi yang disimulasikan terjadi
  saat foto dikirim atau disimpan di sistem lain.
  Tujuan: menguji apakah watermark masih bisa diekstrak
  setelah foto mengalami perubahan geometris.
    """)

    print("  Daftar serangan yang tersedia:\n")
    print(f"  {'No.':<6} {'Nama Serangan':<25} Keterangan")
    print(f"  {'-'*60}")
    print(f"  {'1':<6} {'Rotasi 10°':<25} Foto diputar 10 derajat")
    print(f"  {'2':<6} {'Rotasi 20°':<25} Foto diputar 20 derajat")
    print(f"  {'3':<6} {'Rotasi 30°':<25} Foto diputar 30 derajat (ada di jurnal)")
    print(f"  {'4':<6} {'Rotasi 45°':<25} Foto diputar 45 derajat")
    print(f"  {'5':<6} {'Scaling 0.75':<25} Diperkecil 75% lalu dikembalikan")
    print(f"  {'6':<6} {'Scaling 0.5':<25} Diperkecil 50% (ada di jurnal)")
    print(f"  {'7':<6} {'Scaling 0.3':<25} Diperkecil 30% lalu dikembalikan")
    print(f"  {'8':<6} {'Cropping 10%':<25} Tepi dipotong 10%")
    print(f"  {'9':<6} {'Cropping 25%':<25} Tepi dipotong 25% (ada di jurnal)")
    print(f"  {'10':<6} {'Shearing 0.1':<25} Digeser horizontal 10%")
    print(f"  {'11':<6} {'Shearing 0.2':<25} Digeser horizontal 20%")
    print(f"  {'ALL':<6} {'Semua serangan':<25} Terapkan semua sekaligus")
    print()

    print("  Ketik nomor serangan. Untuk beberapa, pisahkan dengan koma.")
    print("  Contoh: 1,3,6  atau  ALL")
    print()

    while True:
        jawab = input("  Pilihan: ").strip().upper()
        if not jawab:
            print("  Masukkan pilihan.")
            continue

        if jawab == "ALL":
            dipilih = [(k, v[0], v[1]) for k, v in DAFTAR_SERANGAN.items()
                       if k != "ALL"]
            print(f"\n  ✓ Semua {len(dipilih)} serangan akan diterapkan.")
            return dipilih

        # Parse input seperti "1,3,6"
        tokens = [t.strip() for t in jawab.split(",")]
        valid  = []
        error  = False
        for t in tokens:
            if t in DAFTAR_SERANGAN and t != "ALL":
                nama, fn = DAFTAR_SERANGAN[t]
                valid.append((t, nama, fn))
            else:
                print(f"  Pilihan '{t}' tidak valid.")
                error = True
                break

        if not error and valid:
            print(f"\n  ✓ Serangan dipilih:")
            for _, nama, _ in valid:
                print(f"    - {nama}")
            return valid


# ─────────────────────────────────────────────────────────────
# LANGKAH 3: Terapkan serangan dan simpan
# ─────────────────────────────────────────────────────────────

def terapkan_dan_simpan(image: np.ndarray,
                         serangan_list: list,
                         base_name: str,
                         path_wm: str) -> list:
    """
    Terapkan setiap serangan, simpan hasilnya, dan tampilkan perbandingan.

    Return:
      hasil : list dict berisi info setiap serangan yang diterapkan
    """
    print("\n" + "="*55)
    print("  LANGKAH 3 — Menerapkan serangan")
    print("="*55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ts    = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    hasil = []

    from metrics import psnr as hitung_psnr

    print()
    for nomor, nama, fn in serangan_list:
        try:
            attacked = fn(image)

            # Pastikan tipe dan ukuran benar
            if attacked.dtype != np.uint8:
                attacked = np.clip(attacked, 0, 255).astype(np.uint8)
            if attacked.shape != image.shape:
                attacked = cv2.resize(attacked,
                                      (image.shape[1], image.shape[0]))

            # Nama file output
            safe_nama = nama.replace("°", "deg").replace(" ", "_").replace(".", "p")
            filename  = f"{base_name}_{ts}_{safe_nama}.png"
            filepath  = os.path.join(OUTPUT_DIR, filename)
            cv2.imwrite(filepath, attacked)

            p = hitung_psnr(image, attacked)
            print(f"  ✓ {nama:<20} PSNR={p:5.1f} dB  → {filename}")

            hasil.append({
                'nomor'   : nomor,
                'nama'    : nama,
                'filepath': filepath,
                'psnr'    : p,
                'image'   : attacked,
            })

        except Exception as e:
            print(f"  ✗ {nama:<20} ERROR: {e}")

    # Buat gambar grid perbandingan
    if hasil:
        _buat_grid(image, hasil, base_name, ts)

    return hasil


def _buat_grid(asli: np.ndarray, hasil: list, base_name: str, ts: str):
    """
    Buat gambar grid: foto asli di pojok kiri atas,
    lalu semua versi yang diserang berjajar.
    """
    n     = len(hasil) + 1  # +1 untuk foto asli
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 4, nrows * 4))
    fig.patch.set_facecolor('#1a1a2e')

    # Ratakan axes agar mudah diiterasi
    if nrows == 1 and ncols == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [axes]
    elif ncols == 1:
        axes = [[ax] for ax in axes]

    flat_axes = [ax for row in axes for ax in row]

    # Panel pertama: foto asli (terwatermark)
    flat_axes[0].imshow(asli, cmap='gray', vmin=0, vmax=255)
    flat_axes[0].set_title('ASLI\n(terwatermark)',
                            color='white', fontsize=9, pad=6)
    flat_axes[0].axis('off')
    flat_axes[0].set_facecolor('#1a1a2e')

    # Panel berikutnya: tiap serangan
    for i, item in enumerate(hasil):
        ax = flat_axes[i + 1]
        ax.imshow(item['image'], cmap='gray', vmin=0, vmax=255)
        ax.set_title(f"{item['nama']}\nPSNR={item['psnr']:.1f}dB",
                     color='#fbbf24', fontsize=9, pad=6)
        ax.axis('off')
        ax.set_facecolor('#1a1a2e')

    # Sembunyikan panel yang tidak terpakai
    for ax in flat_axes[len(hasil) + 1:]:
        ax.axis('off')
        ax.set_facecolor('#1a1a2e')

    plt.suptitle('Perbandingan Hasil Serangan Geometris',
                 color='white', fontsize=12, y=1.01)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, f"{base_name}_{ts}_grid_serangan.png")
    plt.savefig(path, dpi=110, bbox_inches='tight',
                facecolor='#1a1a2e', edgecolor='none')
    plt.close()

    print(f"\n  ✓ Grid perbandingan : {path}")
    print(f"    → Buka file ini untuk melihat efek semua serangan sekaligus.")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  PROGRAM 2: SIMULASI SERANGAN GEOMETRIS")
    print("="*55)

    image, base, path_wm = pilih_foto()
    serangan_list        = pilih_serangan()
    hasil                = terapkan_dan_simpan(image, serangan_list,
                                               base, path_wm)

    print("\n" + "="*55)
    print("  SELESAI")
    print("="*55)
    print(f"""
  {len(hasil)} foto hasil serangan tersimpan di: {OUTPUT_DIR}/

  Langkah selanjutnya:
  → Jalankan: python extract.py
  → Pilih salah satu foto yang diserang di atas
  → Lihat apakah watermark masih bisa diekstrak
    """)
