# Sistem Deteksi Kerusakan Kendaraan Berbasis Video (YOLOv8)

Prototipe sistem otomatis untuk mendeteksi kerusakan kendaraan bermotor dari foto maupun
video, dibangun sebagai Tugas Akhir S1 Teknik Komputer, Institut Teknologi Sepuluh Nopember.

Sistem mengintegrasikan model deteksi objek **YOLOv8m** (dilatih native pada 6 kelas
kerusakan asli dataset [CarDD](https://cardd-ustc.github.io/): dent, scratch, crack, glass
shatter, lamp broken, tire flat — tanpa pemetaan ulang label) dengan orkestrator alur kerja
**n8n**, mesin inferensi **FastAPI**, antarmuka **Streamlit**, dan basis data **PostgreSQL**,
seluruhnya berjalan sebagai layanan terpisah melalui **Docker Compose**.

Model aktif (v7) mencapai **mAP@0.5 0,721**, **Precision 0,773**, **Recall 0,678** pada set
uji yang belum pernah dilihat model. Uji lapangan tambahan pada video kendaraan nyata (bukan
foto studio) mengungkap kesenjangan domain yang signifikan antara performa di dataset
terkurasi dan kondisi pemakaian nyata — lihat bagian [Catatan Penelitian](#catatan-penelitian)
di bawah.

## Arsitektur

```
┌───────────┐     ┌─────┐     ┌─────────┐     ┌────────────┐
│ Streamlit │────▶│ n8n │────▶│ FastAPI │────▶│ PostgreSQL │
│ (UI web)  │◀────│     │◀────│(YOLOv8m)│     │            │
└───────────┘     └─────┘     └─────────┘     └────────────┘
   port 8501      port 5678   internal only    internal only
```

Streamlit tidak pernah memanggil FastAPI secara langsung — semua permintaan melalui n8n
sebagai orkestrator. Hanya Streamlit dan n8n yang ter-expose ke host; FastAPI dan PostgreSQL
hanya bisa diakses dalam jaringan Docker internal.

| Layanan | Peran |
|---|---|
| `frontend/` (Streamlit) | Unggah foto/video, visualisasi hasil deteksi, riwayat inspeksi |
| `n8n/workflows/` | 4 alur kerja: deteksi, generate PDF, kirim email, ambil riwayat |
| `backend/` (FastAPI) | Inferensi YOLOv8m, pemrosesan video, pembuatan laporan PDF |
| PostgreSQL | Penyimpanan persisten riwayat deteksi (`inference_history`) |

## Struktur Proyek

```
backend/
  app/
    api/routes/       # endpoint FastAPI: inference, pdf, email, history, health
    services/         # yolo_service, pdf_service, email_service
    schemas/          # skema data Pydantic
    ml/weights/        # bobot model (damage_yolov8_v7.pt disertakan)
  requirements.txt
frontend/
  app.py              # aplikasi Streamlit (tab Deteksi & Riwayat)
  requirements.txt
n8n/workflows/         # 4 workflow n8n (JSON, siap diimpor)
training/              # skrip training & evaluasi model YOLOv8
docker-compose.yml
.env.example
```

## Cara Menjalankan (Replikasi)

### Prasyarat
- Docker & Docker Compose
- (Opsional, untuk melatih ulang model) Python 3.10+, GPU NVIDIA + CUDA

### 1. Clone & konfigurasi environment

```bash
git clone https://github.com/<username>/Tugas-Akhir.git
cd Tugas-Akhir
cp .env.example .env
```

Sesuaikan `.env` sesuai kebutuhan — nilai default sudah cukup untuk menjalankan secara lokal.

### 2. Jalankan seluruh sistem

```bash
docker compose up -d --build
```

Model YOLOv8m aktif (`backend/app/ml/weights/damage_yolov8_v7.pt`) sudah disertakan dalam
repo ini, jadi backend bisa langsung melakukan inferensi tanpa training ulang.

### 3. Impor workflow n8n

Buka `http://localhost:5678` (login sesuai `N8N_BASIC_AUTH_USER`/`PASSWORD` di `.env`),
lalu impor keempat file di `n8n/workflows/` (Workflows → Import from File). Aktifkan
(*activate*) masing-masing workflow setelah diimpor.

### 4. Buka aplikasi

Akses antarmuka Streamlit di `http://localhost:8501`. Unggah foto atau video kendaraan pada
tab **Deteksi** untuk menjalankan inferensi.

## Melatih Ulang Model (Opsional)

Dataset CarDD tidak disertakan dalam repo ini (unduh langsung dari
[sumber resminya](https://cardd-ustc.github.io/)). Skrip training ada di `training/`:

```bash
cd training
pip install -r ../backend/requirements.txt ultralytics
python train.py                 # melatih model baru
python plot_results.py          # generate grafik analisis training (9 panel)
```

Path model hasil training baru diatur lewat variabel `YOLO_MODEL_PATH` di `.env`.

## Endpoint API Utama (FastAPI, internal)

| Method | Path | Fungsi |
|---|---|---|
| POST | `/detect` | Inferensi YOLOv8 pada foto/video |
| POST | `/generate-pdf` | Membuat laporan PDF dari hasil deteksi |
| POST | `/send-report` | Membuat PDF + mengirim via email (SMTP) |
| GET | `/history` | Mengambil riwayat deteksi dari database |

## Catatan Penelitian

Evaluasi pada set uji CarDD (785 anotasi, skema 6-kelas asli) menunjukkan performa yang
solid (mAP@0.5 0,721). Namun, pengujian tambahan pada lima video kendaraan nyata yang
direkam secara independen (bukan bagian dari dataset training) mengungkap **kesenjangan
domain yang signifikan**: precision anjlok ke level yang jauh lebih rendah dibanding
performa pada set uji terkurasi. Analisis akar masalah menunjukkan model sering salah
mengenali elemen kendaraan yang utuh dan reflektif (lampu, kaca, logo emboss) sebagai
kerusakan — mengindikasikan pergeseran karakteristik visual antara foto studio yang
terkurasi dengan rekaman video genggam tangan di dunia nyata, bukan semata keterbatasan
skema klasifikasi kelas.

Temuan ini dan pembahasan lengkapnya didokumentasikan dalam naskah Tugas Akhir (tidak
disertakan dalam repo ini).

## Batasan Sistem

- Pemrosesan video memilih satu bingkai representatif per segmen waktu, sehingga kerusakan
  yang hanya tampak pada bingkai lain tidak tercatat dalam laporan.
- Deployment saat ini berbasis CPU (PyTorch CPU-only build) untuk portabilitas image Docker;
  akselerasi GPU melalui NVIDIA Container Toolkit tersedia sebagai jalur peningkatan namun
  belum diaktifkan.
- Belum ada sistem autentikasi/otorisasi pengguna pada antarmuka Streamlit.

## Lisensi

Dataset CarDD tunduk pada lisensinya sendiri — lihat [sumber resmi](https://cardd-ustc.github.io/).
Kode pada repo ini dibuat untuk keperluan Tugas Akhir akademik.
