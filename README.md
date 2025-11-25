# Metode Hybrid Label Discovery Makanan Nusantara
### Clustering Multi-Modal dan Self-Training Iteratif (ACTION 2025)

Repositori ini berisi kode, notebook, dan artefak eksperimen untuk proyek:

> **“Metode Hybrid Label Discovery Makanan Nusantara: Clustering Multi-Modal dan Self-Training Iteratif”**  
> Studi kasus kompetisi **ACTION 2025 – Data Mining (Label Discovery)**.

---

## 1. Ringkasan Singkat

Tantangan utama pada tugas **label discovery** adalah melakukan klasifikasi gambar ketika **data latih tidak memiliki label**. Pada kompetisi ACTION 2025, model harus menemukan dan menyempurnakan pseudo-label untuk **15 kategori makanan tradisional Indonesia** hanya dari citra mentah.

Proyek ini mengusulkan **pipeline hybrid dua fase**:

1. **Fase Unsupervised – Label Discovery**
   - Ekstraksi fitur **multi-modal**:
     - CLIP (vision–language)
     - SigLIP (vision–language dengan sigmoid loss)
     - DINOv2 (visual self-supervised)
   - Fusi embedding (concatenate / weighted average) + normalisasi L2.
   - **Spherical K-Means (K = 15)** dengan ensemble multi-seed.
   - Pemetaan cluster → label kuliner menggunakan **Algoritma Hungarian** dan skor kesesuaian **zero-shot CLIP**.

2. **Fase Supervised – Self-Training Iteratif**
   - Training **ConvNeXt-Base** dengan pseudo-label awal (5-fold cross-validation).
   - Kalibrasi probabilitas dengan **temperature scaling**.
   - Refinement pseudo-label dengan:
     - **DROP**: buang sampel berconfidence < τ.
     - **FLIP**: ganti label jika probabilitas kelas lain jauh lebih tinggi.
   - Ulangi self-training (S-1, S-2, …) sampai kenaikan akurasi validasi < Δ.

Pipeline ini didesain **offline-friendly** (bisa dijalankan di Kaggle/Colab tanpa internet) dan fokus pada **reproducibility** (manifest, seed global, dan artefak eksperimen tersimpan).

---

## 2. Dataset

- Sumber: **ACTION 2025 – Data Mining: Label Discovery Makanan Nusantara**.
- Isi:
  - Folder `train/` — gambar makanan **tanpa label**.
  - Folder `test/` — gambar untuk penilaian leaderboard Kaggle.
- Target akhir: **15 kelas** makanan tradisional Indonesia  
  (*Ayam Bakar, Ayam Betutu, Ayam Goreng, Ayam Pop, Bakso, Coto Makassar, Gado-Gado, Gudeg, Nasi Goreng, Pempek, Rawon, Rendang, Sate Madura, Sate Padang, Soto*).
- **Tidak boleh** menambah data eksternal; seluruh eksperimen hanya memakai dataset resmi.

---

## 3. Metode yang Diusulkan

### 3.1 Fase 1 — Unsupervised Label Discovery

1. **Manifest & Quality Check**
   - Scan seluruh gambar.
   - Simpan `manifest.csv` berisi: `filename`, `sha1`, `width`, `height`, dll.
   - Opsional: cek duplikasi dengan perceptual hashing (pHash/aHash).

2. **Ekstraksi Embedding Multi-Modal**
   - CLIP: embedding gambar & teks (prompt nama makanan).
   - SigLIP: embedding vision–language alternatif.
   - DINOv2: embedding visual murni (self-supervised).
   - Simpan ke `outputs/embeddings/*.npy`.

3. **Fusi Embedding**
   - Normalisasi L2 setiap embedding.
   - Fusi:
     - Concatenate + normalisasi ulang; atau
     - Rata-rata berbobot `(α, β, γ)` untuk (CLIP, SigLIP, DINOv2).
   - Opsional: PCA whitening untuk stabilisasi cosine similarity.

4. **Spherical K-Means + Ensemble Multi-Seed**
   - K = 15, metric: cosine similarity.
   - Jalankan beberapa seed → pilih partisi terbaik:
     - Silhouette score (cosine).
     - Konsistensi anggota cluster antar seed.
   - Eksperimen **over-clustering** (mis. K = 50) lalu merge ke 15 super-kelas.

5. **Pemetaan Cluster → Label (Hungarian + Zero-Shot CLIP)**
   - Hitung matriks skor 15×15:
     - baris: centroid cluster
     - kolom: embedding teks label makanan (CLIP).
   - Jalankan **Hungarian algorithm** untuk pemetaan one-to-one optimal.
   - Hasilnya: pseudo-label awal untuk seluruh gambar train.

---

### 3.2 Fase 2 — Supervised Self-Training (ConvNeXt-Base)

1. **Training Teacher Model**
   - Backbone: **ConvNeXt-Base** (15 output classes).
   - Optimizer: AdamW (`lr = 5e-4`, `weight_decay = 0.05`).
   - Scheduler: cosine decay + 10% warm-up.
   - Trik training:
     - Label smoothing = 0.1
     - EMA = 0.999
     - MixUp (0.1) & CutMix (0.0–0.2)
   - Validasi: **5-fold cross-validation** → out-of-fold (OOF) predictions.

2. **Kalibrasi & Pseudo-Label Filtering**
   - Kalibrasi probabilitas dengan **temperature scaling**.
   - Terapkan dua mekanisme:
     - **DROP**: hapus sampel dengan `max_prob < τ` (mis. τ ≈ 0.8).
     - **FLIP**: ubah label ke kelas kedua jika selisih logit/probabilitas melewati ambang `τ_flip`.

3. **Self-Training Iteratif**
   - Gunakan pseudo-label hasil DROP/FLIP untuk retrain model (S-1, S-2, …).
   - Hentikan ketika kenaikan rata-rata akurasi validasi < Δ (konvergen).
   - Simpan:
     - Checkpoint per fold
     - Kurva training/validation
     - Reliability diagram
     - Daftar sampel DROP/FLIP.

4. **Inference & Submission**
   - Ensemble 5-fold pada set uji.
   - Sinkronisasi dengan `test.csv`.
   - Simpan `submission.csv` dengan format sesuai kompetisi.

---

## 4. Hasil Utama (Ringkas)

- **Baseline mayoritas (BL-0)**: akurasi ≈ **0.100**
- **Zero-shot CLIP (BL-1)**: akurasi ≈ **0.512**
- **Label discovery + fusi multi-modal terbaik**:
  - Akurasi validasi ≈ **0.832** (fusi (α, β, γ) = (0.25, 0.25, 0.50)).
- **Hybrid S-2 (ConvNeXt-Base + 2× self-training)**:
  - Mean 5-fold accuracy ≈ **0.828**
  - Variasi antar seed ± **0.005** (robust).
- Confusion matrix menunjukkan performa hampir sempurna di banyak kelas; error utama pada kelas yang sangat mirip secara visual (mis. **Sate Padang vs Sate Madura**, **Soto vs Rawon**).

---

## 5. Lingkungan & Dependensi

Disarankan menggunakan **Python ≥ 3.10** dengan CUDA (jika tersedia).

Dependensi utama:

- `torch`, `torchvision`
- `timm` (ConvNeXt, ViT, Swin, DINOv2, dll.)
- Implementasi **CLIP** / **SigLIP** (OpenAI/HuggingFace)
- `numpy`, `pandas`
- `scikit-learn`
- `matplotlib`, `seaborn`
- `tqdm`
- Library utilitas lain sesuai kebutuhan notebook.

Contoh instalasi minimal:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install timm scikit-learn matplotlib seaborn tqdm pandas
# Tambahkan paket CLIP / SigLIP sesuai implementasi yang digunakan
