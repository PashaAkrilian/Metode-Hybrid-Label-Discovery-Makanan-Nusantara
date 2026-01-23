# Hybrid Label Discovery for Nusantara Foods
### Multi-Modal Clustering and Iterative Self-Training (ACTION 2025)

This repository contains code, notebooks, and experimental artifacts for the project:

> **"Hybrid Label Discovery for Nusantara Foods: Multi-Modal Clustering and Iterative Self-Training"**  
> Case study for the **ACTION 2025 – Data Mining (Label Discovery)** competition.

## About

This repository focuses on research and implementation of a **hybrid label discovery** method for Indonesian traditional foods. The code and artifacts cover an end-to-end workflow from multi-modal embedding extraction, unsupervised clustering, and cluster-to-class mapping, to iterative self-training that improves pseudo-label quality. The entire process is designed to be reproducible and offline-friendly.

---

## 1. Brief Overview

The main challenge in **label discovery** is image classification when **training data has no labels**. In ACTION 2025, models must find and refine pseudo-labels for **15 Indonesian traditional food categories** from raw images.

This project proposes a **two-phase hybrid pipeline**:

1. **Unsupervised Phase – Label Discovery**
   - **Multi-modal feature extraction**:
     - CLIP (vision–language)
     - SigLIP (vision–language with sigmoid loss)
     - DINOv2 (visual self-supervised)
   - Embedding fusion (concatenate / weighted average) + L2 normalization.
   - **Spherical K-Means (K = 15)** with multi-seed ensemble.
   - Cluster → culinary label mapping using the **Hungarian algorithm** and **zero-shot CLIP** matching.

2. **Supervised Phase – Iterative Self-Training**
   - Train **ConvNeXt-Base** with initial pseudo-labels (5-fold cross-validation).
   - Calibrate probabilities via **temperature scaling**.
   - Refine pseudo-labels with:
     - **DROP**: remove samples with confidence < τ.
     - **FLIP**: change labels if another class is much more probable.
   - Repeat self-training (S-1, S-2, …) until the validation accuracy gain < Δ.

The pipeline is **offline-friendly** (runs on Kaggle/Colab without internet) and emphasizes **reproducibility** (manifest, global seeds, and stored experiment artifacts).

---

## 2. Dataset

- Source: **ACTION 2025 – Data Mining: Label Discovery for Nusantara Foods**.
- Contents:
  - `train/` — food images **without labels**.
  - `test/` — images for the Kaggle leaderboard evaluation.
- Target: **15 Indonesian traditional food classes**  
  (*Ayam Bakar, Ayam Betutu, Ayam Goreng, Ayam Pop, Bakso, Coto Makassar, Gado-Gado, Gudeg, Nasi Goreng, Pempek, Rawon, Rendang, Sate Madura, Sate Padang, Soto*).
- **No external data** is allowed; all experiments use only the official dataset.

---

## 3. Proposed Method

### 3.1 Phase 1 — Unsupervised Label Discovery

1. **Manifest & Quality Check**
   - Scan all images.
   - Save `manifest.csv` containing `filename`, `sha1`, `width`, `height`, etc.
   - Optional: check duplicates with perceptual hashing (pHash/aHash).

2. **Multi-Modal Embedding Extraction**
   - CLIP: image & text embeddings (food-name prompts).
   - SigLIP: alternative vision–language embeddings.
   - DINOv2: purely visual embeddings (self-supervised).
   - Save to `outputs/embeddings/*.npy`.

3. **Embedding Fusion**
   - L2-normalize each embedding.
   - Fusion:
     - Concatenate + renormalize; or
     - Weighted average `(α, β, γ)` for (CLIP, SigLIP, DINOv2).
   - Optional: PCA whitening for cosine similarity stabilization.

4. **Spherical K-Means + Multi-Seed Ensemble**
   - K = 15, metric: cosine similarity.
   - Run multiple seeds → pick the best partition:
     - Silhouette score (cosine).
     - Cluster membership consistency across seeds.
   - Experiment with **over-clustering** (e.g., K = 50) and merge into 15 super-classes.

5. **Cluster → Label Mapping (Hungarian + Zero-Shot CLIP)**
   - Compute a 15×15 score matrix:
     - rows: cluster centroids
     - columns: text embeddings of food labels (CLIP)
   - Run the **Hungarian algorithm** for optimal one-to-one mapping.
   - Result: initial pseudo-labels for all training images.

---

### 3.2 Phase 2 — Supervised Self-Training (ConvNeXt-Base)

1. **Teacher Model Training**
   - Backbone: **ConvNeXt-Base** (15 output classes).
   - Optimizer: AdamW (`lr = 5e-4`, `weight_decay = 0.05`).
   - Scheduler: cosine decay + 10% warm-up.
   - Training tricks:
     - Label smoothing = 0.1
     - EMA = 0.999
     - MixUp (0.1) & CutMix (0.0–0.2)
   - Validation: **5-fold cross-validation** → out-of-fold (OOF) predictions.

2. **Calibration & Pseudo-Label Filtering**
   - Calibrate probabilities with **temperature scaling**.
   - Apply two mechanisms:
     - **DROP**: remove samples with `max_prob < τ` (e.g., τ ≈ 0.8).
     - **FLIP**: change labels to the second class if logit/probability gap exceeds `τ_flip`.

3. **Iterative Self-Training**
   - Retrain with pseudo-labels after DROP/FLIP (S-1, S-2, …).
   - Stop when the average validation accuracy gain < Δ (converged).
   - Save:
     - Checkpoints per fold
     - Training/validation curves
     - Reliability diagrams
     - Lists of DROP/FLIP samples

4. **Inference & Submission**
   - 5-fold ensemble on the test set.
   - Align with `test.csv`.
   - Save `submission.csv` in the competition format.

---

## 4. Key Results (Summary)

- **Majority baseline (BL-0)**: accuracy ≈ **0.100**
- **Zero-shot CLIP (BL-1)**: accuracy ≈ **0.512**
- **Label discovery + best multi-modal fusion**:
  - Validation accuracy ≈ **0.832** (fusion (α, β, γ) = (0.25, 0.25, 0.50)).
- **Hybrid S-2 (ConvNeXt-Base + 2× self-training)**:
  - Mean 5-fold accuracy ≈ **0.828**
  - Seed variation ± **0.005** (robust).
- Confusion matrix shows near-perfect performance for many classes; the main errors occur in visually similar classes (e.g., **Sate Padang vs Sate Madura**, **Soto vs Rawon**).

---

## 5. Environment & Dependencies

Recommended **Python ≥ 3.10** with CUDA (if available).

Main dependencies:

- `torch`, `torchvision`
- `timm` (ConvNeXt, ViT, Swin, DINOv2, etc.)
- **CLIP** / **SigLIP** implementations (OpenAI/HuggingFace)
- `numpy`, `pandas`
- `scikit-learn`
- `matplotlib`, `seaborn`
- `tqdm`
- Other utility libraries as needed by the notebooks

Minimal installation example:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install timm scikit-learn matplotlib seaborn tqdm pandas
# Add CLIP / SigLIP packages according to the chosen implementation
```
