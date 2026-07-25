# IRAS Dashboard — Versi Revisi untuk VS Code

Dashboard ini merupakan versi web yang lebih fokus pada **pengguna**, bukan sekadar menampilkan seluruh hasil analisis seperti notebook. Struktur halaman dirancang agar lebih cocok untuk presentasi, eksplorasi wilayah, dan simulasi cepat.

## Halaman utama

1. **Beranda**  
   Ringkasan kondisi Jawa Timur, tren kemiskinan, wilayah prioritas, dan indikator penting.

2. **Profil Wilayah**  
   Menampilkan profil kabupaten/kota, tren, posisi relatif, dan saran tindak lanjut.

3. **Prediksi Risiko**  
   Simulasi model AdaBoost berdasarkan indikator sosial, ekonomi, dan kesehatan.

4. **Cluster Wilayah**  
   Menampilkan hasil segmentasi wilayah dan karakteristik setiap cluster.

5. **Insight Kebijakan**  
   Daftar prioritas dan rekomendasi pendidikan, ekonomi, dan kesehatan.

6. **Tentang IRAS**  
   Bagian teknis: evaluasi model, metodologi, sumber data, dan unduhan data.

## Cara menjalankan di VS Code

### 1. Buka folder proyek
Ekstrak file ZIP lalu buka folder `IRAS_Dashboard_VSCode_Revisi` di VS Code.

### 2. Buat virtual environment

#### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependensi
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Jalankan aplikasi
```bash
streamlit run app.py
```

Lalu buka browser pada:
```text
http://localhost:8501
```

## Catatan penting
- Logo IRAS sudah dimasukkan ke folder `assets/logo_iras.png`.
- Model akhir yang dipakai adalah **AdaBoost**.
- Dashboard ini menggunakan data panel kabupaten/kota Jawa Timur tahun **2021–2025**.
- Hasil prediksi bersifat **relatif** terhadap median tahunan dan **bukan** angka kemiskinan resmi BPS.

## Struktur folder penting
```text
IRAS_Dashboard_VSCode_Revisi/
├── app.py
├── utils.py
├── requirements.txt
├── assets/
│   ├── style.css
│   └── logo_iras.png
├── data/
├── models/
└── results/
```
