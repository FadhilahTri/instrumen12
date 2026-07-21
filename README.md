# InstruScan — Klasifikasi Alat Musik dengan Transfer Learning Xception

Aplikasi web berbasis Flask yang mengklasifikasikan 10 jenis alat musik dari
foto yang diunggah pengguna, menggunakan model Xception (transfer learning
dari ImageNet, fine-tuned).

## Kelas yang dikenali
Clarinet, Drums, Flute, Guitar, Harmonica, Piano, Saxaphone, Trombone,
Trumpet, Violin

## Menjalankan secara lokal

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Buka `http://localhost:5000` di browser.

## Struktur Project

```
instrument-app/
├── app.py                  # Flask app utama
├── requirements.txt
├── model/
│   ├── instrument_classifier_xception.keras
│   └── class_names.json
├── templates/
│   └── index.html
└── static/
    └── uploads/            # tempat gambar upload disimpan sementara
```

## Deploy ke Render

1. Push project ini ke GitHub.
2. Buat Web Service baru di [render.com](https://render.com), hubungkan repo.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `gunicorn app:app`
5. Pastikan plan yang dipilih punya cukup RAM (model + TensorFlow butuh
   minimal 512MB, disarankan pakai tier gratis yang mendukung ini atau tier
   berbayar terendah jika free tier gagal karena OOM).

## Model

- Arsitektur: Xception (ImageNet pretrained) + GlobalAveragePooling2D +
  Dense(256) + Dropout(0.5) + Dense(10, softmax)
- Training: 2 tahap — feature extraction (base frozen) lalu fine-tuning
  (30 layer terakhir Xception di-unfreeze)
- Akurasi test: 98%
- Input size: 299×299×3
