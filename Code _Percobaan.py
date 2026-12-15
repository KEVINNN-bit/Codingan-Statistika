import os
import gc
import sys
import time
import random
import platform
import cv2
import qrcode
import numpy as np
import pandas as pd
from PIL import Image

# ==========================================
# 1. KONFIGURASI EKSPERIMEN (RANDOM SEED)
# ==========================================
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

JUMLAH_REPLIKASI = 17  # 3 level x 2 level x 17 = 102 unit percobaan
PENGULANGAN_INTERNAL = 10  # Rata-rata 10x scan per unit agar bebas jitter OS

LEVEL_EC = {
    "Low (7%)": qrcode.constants.ERROR_CORRECT_L,
    "Medium (15%)": qrcode.constants.ERROR_CORRECT_M,
    "High (30%)": qrcode.constants.ERROR_CORRECT_H,
}

LEVEL_UKURAN = {
    "Kecil (150x150)": 150,
    "Besar (300x300)": 300,
}

# Folder untuk menyimpan 6 contoh gambar QR (untuk Lampiran/Bab 3)
os.makedirs("contoh_qr", exist_ok=True)

# ==========================================
# 2. GENERATOR DATA DUMMY PRESENSI CAMPUS EXPO
# ==========================================
nama_depan = [
    "Alya", "Aldi", "Bayu", "Dika", "Ely", "Fajar", "Gita",
    "Intan", "Joko", "Maya", "Naufal", "Putri",
    "Rafi", "Siti", "Zaki"
]
nama_belakang = [
    "Pratama", "Hadi", "Wijaya", "Lestari", "Hidayat",
    "Atmaja", "Purnama", "Kusuma", "Permata", "Utami"
]
daftar_kelas = ["XII-1", "XII-2", "XII-3", "XII-4", "XII-5", "XII-6"]

def buat_payload_presensi(nomor_urut):
    absen = f"{(nomor_urut % 36) + 1:02d}"
    nama = f"{random.choice(nama_depan)} {random.choice(nama_belakang)}"
    kelas = random.choice(daftar_kelas)
    # Format data presensi: NomorAbsen;Nama;Kelas
    return f"{absen};{nama};{kelas}"

def buat_gambar_qr_cv(payload, ec_const, ukuran_px, simpan_path=None):
    qr = qrcode.QRCode(
        version=None,
        error_correction=ec_const,
        box_size=10,
        border=4,
    )
    qr.add_data(payload)
    qr.make(fit=True)

    img_pil = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    img_resized = img_pil.resize((ukuran_px, ukuran_px), Image.Resampling.LANCZOS)

    if simpan_path:
        img_resized.save(simpan_path)

    # Konversi ke format array BGR OpenCV
    img_cv = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2BGR)
    return img_cv

# ==========================================
# 3. SUSUN 102 UNIT PERCOBAAN & ACAK URUTAN
# ==========================================
daftar_percobaan = []
id_peserta = 1

for nama_ec, konstanta_ec in LEVEL_EC.items():
    for nama_ukuran, nilai_px in LEVEL_UKURAN.items():
        for rep in range(1, JUMLAH_REPLIKASI + 1):
            payload = buat_payload_presensi(id_peserta)
            daftar_percobaan.append({
                "Replikasi": rep,
                "Error_Correction": nama_ec,
                "EC_Const": konstanta_ec,
                "Ukuran_Gambar": nama_ukuran,
                "Ukuran_Px": nilai_px,
                "Payload": payload,
                "Panjang_Karakter": len(payload),
            })
            id_peserta += 1

# Acak urutan eksekusi eksperimen (prinsip randomization)
random.shuffle(daftar_percobaan)

# ==========================================
# 4. WARM-UP & EKSEKUSI PENGUKURAN
# ==========================================
detector = cv2.QRCodeDetector()

print("Melakukan warm-up sistem...")
dummy_img = buat_gambar_qr_cv("01;Warmup Sistem;XII-1", qrcode.constants.ERROR_CORRECT_M, 300)
for _ in range(15):
    detector.detectAndDecode(dummy_img)

print(f"Memulai eksperimen ({len(daftar_percobaan)} unit percobaan)...")
hasil_eksperimen = []
contoh_tersimpan = set()

for urutan, item in enumerate(daftar_percobaan, start=1):
    kunci_kombinasi = (item["Error_Correction"], item["Ukuran_Gambar"])
    simpan_path = None
    if kunci_kombinasi not in contoh_tersimpan:
        nama_file = f"contoh_qr/qr_{item['Error_Correction'].split()[0]}_{item['Ukuran_Px']}px.png"
        simpan_path = nama_file
        contoh_tersimpan.add(kunci_kombinasi)

    # Generate gambar QR sebelum pengukuran waktu scan dimulai
    img_cv = buat_gambar_qr_cv(item["Payload"], item["EC_Const"], item["Ukuran_Px"], simpan_path)

    # Bersihkan memori sebelum pengukuran agar tidak terganggu garbage collector
    gc.collect()

    # Ukur waktu pembacaan (decoding) QR Code
    berhasil = True
    t_mulai = time.perf_counter()
    for _ in range(PENGULANGAN_INTERNAL):
        teks_terbaca, _, _ = detector.detectAndDecode(img_cv)
        if teks_terbaca != item["Payload"]:
            berhasil = False
    t_selesai = time.perf_counter()

    # Hitung rata-rata waktu per 1x pemindaian dalam milidetik (ms)
    waktu_ms = ((t_selesai - t_mulai) / PENGULANGAN_INTERNAL) * 1000

    hasil_eksperimen.append({
        "Urutan_Uji": urutan,
        "Error_Correction": item["Error_Correction"],
        "Ukuran_Gambar": item["Ukuran_Gambar"],
        "Replikasi": item["Replikasi"],
        "Panjang_Karakter": item["Panjang_Karakter"],
        "Payload_Dummy": item["Payload"],
        "Status_Terbaca": "Berhasil" if berhasil else "Gagal",
        "Waktu_Pembacaan_ms": round(waktu_ms, 4),
    })

# ==========================================
# 5. SIMPAN DATASET & RINGKASAN AWAL
# ==========================================
df = pd.DataFrame(hasil_eksperimen)
nama_csv = "dataset_eksperimen_qr.csv"
df.to_csv(nama_csv, index=False)

print("\n=== EKSPERIMEN SELESAI ===")
print(f"Lingkungan Uji : Python {sys.version.split()[0]} | OS {platform.system()} {platform.release()}")
print(f"Dataset disimpan ke : {nama_csv} ({len(df)} baris)")
print(f"Jumlah scan gagal   : {(df['Status_Terbaca'] == 'Gagal').sum()}")
if (df["Status_Terbaca"] == "Gagal").any():
    print("\nDetail baris yang gagal terbaca:")
    print(df[df["Status_Terbaca"] == "Gagal"][["Error_Correction", "Ukuran_Gambar", "Panjang_Karakter", "Payload_Dummy"]])

print("\nRingkasan Rata-rata Waktu Pembacaan (ms) per Kombinasi:")
ringkasan = df.groupby(["Error_Correction", "Ukuran_Gambar"])["Waktu_Pembacaan_ms"].agg(
    n="count", mean="mean", std="std", min="min", max="max"
)
print(ringkasan.round(4))