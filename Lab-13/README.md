# Lab 13: Vision Transformer (ViT) vs. CNN

**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**

This lab implements and compares a 3-layer Convolutional Neural Network (**Model A**) against a compact Vision Transformer (**Model B: Mini-ViT**) on a balanced 4-class CIFAR-10 subset, then tests how both models respond when spatial layout is corrupted via a 4×4 patch shuffle.

---

## Personalization & Reproducibility

Following the lab personalization rule, the last two non-zero digits of roll number `FA23-BAI-003` are extracted as:

- **Roll Number:** `FA23-BAI-003`
- **$d_1 = 3$, $d_2 = 3$**
- **`random_seed`:** `(3 × 10) + 3 = 33`

All dataset sampling, weight initialization, training shuffles, and test-set patch permutations are seeded with `33` in [`lab13_vit_vs_cnn.py`](./lab13_vit_vs_cnn.py).

---

## Experimental Setup

- **Dataset:** Balanced 4-class subset of CIFAR-10 (`Airplane`, `Automobile`, `Bird`, `Cat`)
  - **Training set:** 2,000 images (500 per class)
  - **Test set 1 (Original):** 500 unshuffled images (125 per class)
  - **Test set 2 (Patch-Shuffled):** Same 500 test images split into a 4×4 grid (16 blocks of 8×8 pixels) and randomly permuted per image
- **Training Configuration:** 10 epochs, batch size 64, Adam optimizer (`lr = 1e-3`), Cross-Entropy loss on CPU
- **Model A — Standard CNN:** 3 convolutional stages (`Conv2d → ReLU → MaxPool2d`, channels `3 → 16 → 32 → 64`) followed by a linear classifier (`1024 → 4`)
- **Model B — Mini-ViT:** `4 × 4` non-overlapping patches (`8 × 8 = 64` tokens), embedding dimension `D = 32`, learnable `[CLS]` token and positional embeddings, 2 Transformer Encoder blocks, and 2 self-attention heads

---

## Results Summary

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
| :--- | :---: | :---: |
| **Total Trainable Parameters** | 27,684 | 20,964 |
| **Training Time (10 Epochs)** | 14.05 s | 31.69 s |
| **Accuracy on Original Test Set (%)** | **72.00%** | 63.20% |
| **Accuracy on Patch-Shuffled Test Set (%)** | 46.80% | **61.40%** |
| **Accuracy Drop ($\Delta\%$)** | **25.20%** | **1.80%** |

---

## Visual Analysis & Graphs

### 1. Training Dynamics (10 Epochs)

On only 2,000 training images, the CNN converges faster and reaches a higher training accuracy (**79.30%** vs. **65.95%**) within 10 epochs. Convolutional weight sharing and local receptive fields give the CNN a strong built-in spatial prior, allowing it to extract useful edges and textures right from the first few epochs.

![Training Loss and Accuracy Curves](./assets/training_curves.png)

### 2. Original vs. Patch-Shuffled Accuracy

On clean test images, the CNN leads by **+8.80%** (`72.00%` vs. `63.20%`). Once the 4×4 spatial grid is shuffled, however, the CNN drops sharply by **25.20 percentage points** down to `46.80%` — still above random chance (`25%`) because local 8×8 textures survive inside each block, but clearly disrupted by broken global structure in its pooled spatial feature map. Meanwhile, Mini-ViT drops by only **1.80%** (`63.20%` → `61.40%`), outperforming the CNN on the corrupted set.

![Accuracy Comparison and Robustness Drop](./assets/accuracy_comparison.png)

### 3. Per-Class Breakdown

Breaking accuracy down by class highlights where spatial structure matters most:
- **Airplane** and **Automobile** suffer the largest CNN drops (`90.4% → 58.4%` and `78.4% → 49.6%`) because their silhouettes and horizon context depend heavily on consistent spatial layout.
- **Mini-ViT** maintains steady accuracy across all four classes (`Airplane` holds at `70.4%`, `Cat` moves only slightly from `67.2%` to `65.6%`), indicating that in this low-data, 10-epoch regime its self-attention layers rely largely on patch-level appearance and content aggregation rather than rigid positional templates.

![Per-Class Accuracy Breakdown](./assets/per_class_accuracy.png)

### 4. Qualitative Patch-Shuffled Samples

Below are representative test images from each class alongside their 4×4 block-shuffled versions and the predictions made by both models.

![Qualitative Original vs Patch-Shuffled Samples](./assets/patch_shuffle_samples.png)

---

## Key Takeaways

1. **Small-Data Inductive Bias:** With just 2,000 training samples from scratch, CNNs outperform ViTs on clean images (`72.00%` vs. `63.20%`) because *locality* and *translation equivariance* are hard-coded into convolution kernels, whereas ViTs must learn spatial relationships purely from data.
2. **Global Attention vs. Rigid Spatial Heads:** Because the CNN flattens its final `64 × 4 × 4` feature map into a position-sensitive linear classifier, shuffling 8×8 blocks disrupts both boundary convolutions and the spatial layout expected by the classifier head (`-25.20%` drop). In contrast, Mini-ViT processes tokens through global self-attention, making it far less brittle under coarse block permutations (`-1.80%` drop).
3. **Compute Trade-off:** Even with fewer parameters (`20,964` vs. `27,684`), Mini-ViT takes more than twice as long per epoch (`31.69 s` vs. `14.05 s`) on CPU due to self-attention's $\mathcal{O}(N^2)$ token interactions across `65` tokens (`64` patches + `[CLS]`).

---

## Running the Experiment

```bash
pip install -r requirements.txt
python Lab-13/lab13_vit_vs_cnn.py
```

The script automatically caches the balanced 4-class CIFAR-10 subset in `Lab-13/data/`, trains both models with seed `33`, writes `Lab-13/results.json`, and regenerates all figures in `Lab-13/assets/`.
