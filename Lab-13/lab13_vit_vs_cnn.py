"""
Lab 13: Vision Transformer (ViT) vs. CNN
Inductive Bias, Patch Shuffling & Self-Attention Dynamics

Student Roll Number: FA23-BAI-003
Last two non-zero digits: d1 = 3, d2 = 3
Personal random seed: (d1 * 10) + d2 = 33
"""

import io
import json
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision
import torchvision.transforms as transforms


# ---------------------------------------------------------------------------
# Configuration & Personalization
# ---------------------------------------------------------------------------
ROLL_NUMBER = "FA23-BAI-003"
D1, D2 = 3, 3  # Last two non-zero digits of FA23-BAI-003
RANDOM_SEED = (D1 * 10) + D2  # 33

SELECTED_CLASSES = [0, 1, 2, 3]  # Airplane, Automobile, Bird, Cat
CLASS_NAMES = ["Airplane", "Automobile", "Bird", "Cat"]
TRAIN_SIZE = 2000  # 500 per class
TEST_SIZE = 500    # 125 per class
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 1e-3

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
RESULTS_PATH = BASE_DIR / "results.json"


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Dataset Preparation (4-Class CIFAR-10 Subset + 4x4 Grid Patch Shuffling)
# ---------------------------------------------------------------------------
def _fetch_json(url: str, retries: int = 8) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if attempt == retries - 1:
                raise
            wait = int(e.headers.get("Retry-After", 0)) if e.code == 429 else 0
            time.sleep(max(wait, 2.0 * (attempt + 1)))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))


def _fetch_image_tensor(item: tuple) -> tuple:
    img_url, label = item
    for attempt in range(5):
        try:
            req = urllib.request.Request(img_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                img = Image.open(io.BytesIO(resp.read())).convert("RGB")
                arr = np.asarray(img, dtype=np.uint8)
                tensor = torch.from_numpy(arr).permute(2, 0, 1)
                return tensor, label
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.0 * (attempt + 1))


def _fetch_split_from_hf(split: str, target_classes: list, per_class: int, seed: int) -> TensorDataset:
    counts = {c: 0 for c in target_classes}
    candidates = []
    offset = 0
    page_size = 100
    max_rows = 50000 if split == "train" else 10000

    # Collect slightly more than needed then sample deterministically with seed
    target_pool = int(per_class * 1.1)
    while offset < max_rows and any(counts[c] < target_pool for c in target_classes):
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset=uoft-cs%2Fcifar10&config=plain_text&split={split}&offset={offset}&length={page_size}"
        )
        data = _fetch_json(url)
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            lbl = int(r["row"]["label"])
            if lbl in counts and counts[lbl] < target_pool:
                candidates.append((r["row"]["img"]["src"], lbl))
                counts[lbl] += 1
        offset += page_size
        if offset % 1000 == 0:
            print(f"  [{split}] Indexed {offset} rows -> counts={counts}")
        time.sleep(0.35)

    rng = random.Random(seed)
    by_class = {c: [] for c in target_classes}
    for src, lbl in candidates:
        by_class[lbl].append((src, lbl))

    selected = []
    for c in target_classes:
        pool = by_class[c]
        rng.shuffle(pool)
        selected.extend(pool[:per_class])
    rng.shuffle(selected)

    print(f"Fetching {len(selected)} {split} images for classes {CLASS_NAMES}...")
    images = [None] * len(selected)
    labels = [0] * len(selected)
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures = {pool.submit(_fetch_image_tensor, item): idx for idx, item in enumerate(selected)}
        for fut in as_completed(futures):
            idx = futures[fut]
            tensor, lbl = fut.result()
            images[idx] = tensor
            labels[idx] = lbl

    return TensorDataset(torch.stack(images), torch.tensor(labels, dtype=torch.long))


class NormalizedSubsetDataset(Dataset):
    """Applies CIFAR-10 normalization on top of uint8 (C, H, W) tensor dataset."""

    def __init__(self, base_ds, transform):
        self.base_ds = base_ds
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        img_u8, label = self.base_ds[idx]
        if isinstance(img_u8, torch.Tensor):
            img_float = img_u8.float() / 255.0
            mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
            std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
            return (img_float - mean) / std, int(label)
        return self.transform(img_u8), int(label)


def load_cifar10_datasets(transform):
    """Load balanced 4-class CIFAR-10 train (2,000) and test (500) subsets."""
    cache_path = DATA_DIR / f"cifar10_4class_seed{RANDOM_SEED}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, weights_only=True)
        train_ds = TensorDataset(cached["train_x"], cached["train_y"])
        test_ds = TensorDataset(cached["test_x"], cached["test_y"])
        return NormalizedSubsetDataset(train_ds, transform), NormalizedSubsetDataset(test_ds, transform)

    # Use local torchvision extraction if already present
    if (DATA_DIR / "cifar-10-batches-py").exists():
        train_full = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=transform)
        test_full = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=transform)
        return (
            build_balanced_subset(train_full, SELECTED_CLASSES, TRAIN_SIZE, RANDOM_SEED),
            build_balanced_subset(test_full, SELECTED_CLASSES, TEST_SIZE, RANDOM_SEED),
        )

    train_ds = _fetch_split_from_hf("train", SELECTED_CLASSES, TRAIN_SIZE // len(SELECTED_CLASSES), RANDOM_SEED)
    test_ds = _fetch_split_from_hf("test", SELECTED_CLASSES, TEST_SIZE // len(SELECTED_CLASSES), RANDOM_SEED)
    torch.save(
        {
            "train_x": train_ds.tensors[0],
            "train_y": train_ds.tensors[1],
            "test_x": test_ds.tensors[0],
            "test_y": test_ds.tensors[1],
        },
        cache_path,
    )
    return NormalizedSubsetDataset(train_ds, transform), NormalizedSubsetDataset(test_ds, transform)


def build_balanced_subset(dataset, target_classes, total_samples, seed):
    """Select an equal number of samples per class from CIFAR-10."""
    rng = random.Random(seed)
    per_class = total_samples // len(target_classes)
    class_to_indices = {c: [] for c in target_classes}

    for idx, label in enumerate(dataset.targets):
        if label in class_to_indices:
            class_to_indices[label].append(idx)

    selected = []
    for c in target_classes:
        indices = class_to_indices[c]
        rng.shuffle(indices)
        selected.extend(indices[:per_class])

    rng.shuffle(selected)
    return torch.utils.data.Subset(dataset, selected)


class PatchShuffledDataset(Dataset):
    """
    Partitions each 32x32 image into a 4x4 grid of 16 spatial blocks (8x8 px each)
    and applies a random permutation to those blocks.
    """

    def __init__(self, base_dataset, grid_size: int = 4, seed: int = 33):
        self.base_dataset = base_dataset
        self.grid_size = grid_size
        self.images = []
        self.labels = []

        rng = torch.Generator().manual_seed(seed)
        for img, label in base_dataset:
            shuffled = self._shuffle_blocks(img, rng)
            self.images.append(shuffled)
            self.labels.append(label)

    def _shuffle_blocks(self, img: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        c, h, w = img.shape
        bh, bw = h // self.grid_size, w // self.grid_size
        # Split (C, H, W) -> (grid*grid, C, bh, bw)
        blocks = (
            img.unfold(1, bh, bh)
               .unfold(2, bw, bw)
               .permute(1, 2, 0, 3, 4)
               .reshape(self.grid_size * self.grid_size, c, bh, bw)
        )
        perm = torch.randperm(self.grid_size * self.grid_size, generator=rng)
        blocks = blocks[perm]
        # Reassemble into (C, H, W)
        blocks = blocks.reshape(self.grid_size, self.grid_size, c, bh, bw)
        return blocks.permute(2, 0, 3, 1, 4).reshape(c, h, w)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# Model A: 3-Layer Standard CNN
# ---------------------------------------------------------------------------
class StandardCNN(nn.Module):
    """3-layer CNN (Conv2d -> ReLU -> MaxPool2d) with a linear classifier head."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32 -> 16x16

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16 -> 8x8

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8 -> 4x4
        )
        self.classifier = nn.Linear(64 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Model B: Mini-ViT (4x4 patches, D=32, 2 encoder blocks, 2 heads)
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block with multi-head self-attention and MLP."""

    def __init__(self, embed_dim: int = 32, num_heads: int = 2, mlp_ratio: int = 2, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed, need_weights=True, average_attn_weights=True)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class MiniViT(nn.Module):
    """Mini Vision Transformer for 32x32 images with 4x4 non-overlapping patches."""

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 4,
        embed_dim: int = 32,
        depth: int = 2,
        num_heads: int = 2,
    ):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2  # 8 * 8 = 64
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim=embed_dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        bsz = x.shape[0]
        # (B, D, 8, 8) -> (B, 64, D)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls_tokens, patches], dim=1) + self.pos_embed

        attn_maps = []
        for block in self.blocks:
            tokens, attn_w = block(tokens)
            attn_maps.append(attn_w)

        cls_out = self.norm(tokens[:, 0])
        logits = self.head(cls_out)
        if return_attn:
            return logits, attn_maps
        return logits


# ---------------------------------------------------------------------------
# Training & Evaluation Utilities
# ---------------------------------------------------------------------------
def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model: nn.Module, train_loader: DataLoader, device: torch.device, epochs: int = 10):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "train_acc": []}
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)
        print(f"  Epoch {epoch:02d}/{epochs} | Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}%")

    elapsed = time.perf_counter() - start_time
    return history, elapsed


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    correct = 0
    total = 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = 100.0 * correct / total
    per_class = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_mask = [i for i, y in enumerate(all_labels) if y == cls_idx]
        cls_correct = sum(1 for i in cls_mask if all_preds[i] == all_labels[i])
        per_class[cls_name] = 100.0 * cls_correct / len(cls_mask)
    return acc, per_class


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------
def denormalize(img_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    img = (img_tensor.cpu() * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def plot_training_curves(cnn_hist, vit_hist, out_path: Path):
    epochs = range(1, len(cnn_hist["train_loss"]) + 1)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=160)

    # Loss subplot
    axes[0].plot(epochs, cnn_hist["train_loss"], marker="o", linewidth=2.2, color="#1f77b4", label="Model A: CNN")
    axes[0].plot(epochs, vit_hist["train_loss"], marker="s", linewidth=2.2, color="#d95f02", label="Model B: Mini-ViT")
    axes[0].set_title("Training Loss (10 Epochs)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(list(epochs))
    axes[0].legend(frameon=True)

    # Accuracy subplot
    axes[1].plot(epochs, cnn_hist["train_acc"], marker="o", linewidth=2.2, color="#1f77b4", label="Model A: CNN")
    axes[1].plot(epochs, vit_hist["train_acc"], marker="s", linewidth=2.2, color="#d95f02", label="Model B: Mini-ViT")
    axes[1].set_title("Training Accuracy (10 Epochs)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(list(epochs))
    axes[1].set_ylim(20, 100)
    axes[1].legend(frameon=True)

    fig.suptitle(
        f"CNN vs. Mini-ViT Training Dynamics on 4-Class CIFAR-10 (Seed={RANDOM_SEED})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_comparison(results: dict, out_path: Path):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=160, gridspec_kw={"width_ratios": [1.5, 1]})

    models = ["Model A\n(Standard CNN)", "Model B\n(Mini-ViT)"]
    orig_acc = [results["cnn"]["orig_acc"], results["vit"]["orig_acc"]]
    shuf_acc = [results["cnn"]["shuf_acc"], results["vit"]["shuf_acc"]]
    drops = [results["cnn"]["acc_drop"], results["vit"]["acc_drop"]]

    x = np.arange(len(models))
    width = 0.34

    bars1 = axes[0].bar(x - width / 2, orig_acc, width, label="Original Test Set", color="#2b8cbe")
    bars2 = axes[0].bar(x + width / 2, shuf_acc, width, label="Patch-Shuffled (4x4 Grid)", color="#e34a33")

    axes[0].set_ylabel("Classification Accuracy (%)")
    axes[0].set_title("Original vs. Patch-Shuffled Test Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0, 100)
    axes[0].axhline(25.0, linestyle="--", color="gray", linewidth=1, label="Random Chance (25%)")
    axes[0].legend(loc="upper right", frameon=True)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold", fontsize=9.5)

    # Accuracy Drop subplot
    drop_bars = axes[1].bar(models, drops, width=0.48, color=["#1f77b4", "#d95f02"])
    axes[1].set_ylabel("Accuracy Drop Δ (%)")
    axes[1].set_title("Robustness Drop Under Patch Shuffling", fontsize=12, fontweight="bold")
    axes[1].set_ylim(0, max(drops) * 1.3 + 5)

    for bar in drop_bars:
        h = bar.get_height()
        axes[1].annotate(f"-{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold", fontsize=10)

    fig.suptitle(
        f"Inductive Bias vs. Global Attention Under Spatial Corruption ({ROLL_NUMBER}, Seed={RANDOM_SEED})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_patch_shuffle_samples(orig_ds, shuf_ds, cnn_model, vit_model, device, out_path: Path):
    plt.style.use("default")
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), dpi=160)

    # Pick one example from each class
    chosen = {}
    for idx in range(len(orig_ds)):
        _, label = orig_ds[idx]
        if label not in chosen:
            chosen[label] = idx
        if len(chosen) == 4:
            break

    cnn_model.eval()
    vit_model.eval()

    for col, cls_idx in enumerate(sorted(chosen.keys())):
        idx = chosen[cls_idx]
        orig_img, label = orig_ds[idx]
        shuf_img, _ = shuf_ds[idx]

        with torch.no_grad():
            cnn_orig = CLASS_NAMES[cnn_model(orig_img.unsqueeze(0).to(device)).argmax(1).item()]
            vit_orig = CLASS_NAMES[vit_model(orig_img.unsqueeze(0).to(device)).argmax(1).item()]
            cnn_shuf = CLASS_NAMES[cnn_model(shuf_img.unsqueeze(0).to(device)).argmax(1).item()]
            vit_shuf = CLASS_NAMES[vit_model(shuf_img.unsqueeze(0).to(device)).argmax(1).item()]

        axes[0, col].imshow(denormalize(orig_img))
        axes[0, col].set_title(
            f"True: {CLASS_NAMES[label]}\nCNN: {cnn_orig} | ViT: {vit_orig}",
            fontsize=9.5,
        )
        axes[0, col].axis("off")

        axes[1, col].imshow(denormalize(shuf_img))
        axes[1, col].set_title(
            f"4x4 Patch-Shuffled\nCNN: {cnn_shuf} | ViT: {vit_shuf}",
            fontsize=9.5,
        )
        axes[1, col].axis("off")

    fig.suptitle("Qualitative Comparison: Original vs. 4x4 Patch-Shuffled Test Images", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_accuracy(results: dict, out_path: Path):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=160)

    x = np.arange(len(CLASS_NAMES))
    width = 0.2

    series = [
        ("CNN (Original)", [results["cnn"]["per_class_orig"][c] for c in CLASS_NAMES], "#1f77b4"),
        ("CNN (Shuffled)", [results["cnn"]["per_class_shuf"][c] for c in CLASS_NAMES], "#6baed6"),
        ("Mini-ViT (Original)", [results["vit"]["per_class_orig"][c] for c in CLASS_NAMES], "#d95f02"),
        ("Mini-ViT (Shuffled)", [results["vit"]["per_class_shuf"][c] for c in CLASS_NAMES], "#fdae6b"),
    ]

    for i, (label, vals, color) in enumerate(series):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Class Accuracy Breakdown: Original vs. Patch-Shuffled", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, fontsize=10.5)
    ax.set_ylim(0, 105)
    ax.legend(ncol=2, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Roll Number: {ROLL_NUMBER} | d1={D1}, d2={D2} | Seed={RANDOM_SEED} | Device={device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_subset, test_orig = load_cifar10_datasets(transform)
    test_shuf = PatchShuffledDataset(test_orig, grid_size=4, seed=RANDOM_SEED)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
    test_orig_loader = DataLoader(test_orig, batch_size=BATCH_SIZE, shuffle=False)
    test_shuf_loader = DataLoader(test_shuf, batch_size=BATCH_SIZE, shuffle=False)

    # Train Model A: Standard CNN
    set_seed(RANDOM_SEED)
    cnn = StandardCNN(num_classes=len(SELECTED_CLASSES)).to(device)
    cnn_params = count_parameters(cnn)
    print(f"\n[Model A: Standard CNN] Trainable Parameters: {cnn_params:,}")
    cnn_hist, cnn_time = train_model(cnn, train_loader, device, epochs=EPOCHS)
    cnn_orig_acc, cnn_pc_orig = evaluate_model(cnn, test_orig_loader, device)
    cnn_shuf_acc, cnn_pc_shuf = evaluate_model(cnn, test_shuf_loader, device)

    # Train Model B: Mini-ViT
    set_seed(RANDOM_SEED)
    vit = MiniViT(num_classes=len(SELECTED_CLASSES), embed_dim=32, depth=2, num_heads=2).to(device)
    vit_params = count_parameters(vit)
    print(f"\n[Model B: Mini-ViT] Trainable Parameters: {vit_params:,}")
    vit_hist, vit_time = train_model(vit, train_loader, device, epochs=EPOCHS)
    vit_orig_acc, vit_pc_orig = evaluate_model(vit, test_orig_loader, device)
    vit_shuf_acc, vit_pc_shuf = evaluate_model(vit, test_shuf_loader, device)

    results = {
        "roll_number": ROLL_NUMBER,
        "d1": D1,
        "d2": D2,
        "random_seed": RANDOM_SEED,
        "classes": CLASS_NAMES,
        "train_size": len(train_subset),
        "test_size": len(test_orig),
        "epochs": EPOCHS,
        "cnn": {
            "params": cnn_params,
            "train_time_sec": round(cnn_time, 2),
            "orig_acc": round(cnn_orig_acc, 2),
            "shuf_acc": round(cnn_shuf_acc, 2),
            "acc_drop": round(cnn_orig_acc - cnn_shuf_acc, 2),
            "history": cnn_hist,
            "per_class_orig": cnn_pc_orig,
            "per_class_shuf": cnn_pc_shuf,
        },
        "vit": {
            "params": vit_params,
            "train_time_sec": round(vit_time, 2),
            "orig_acc": round(vit_orig_acc, 2),
            "shuf_acc": round(vit_shuf_acc, 2),
            "acc_drop": round(vit_orig_acc - vit_shuf_acc, 2),
            "history": vit_hist,
            "per_class_orig": vit_pc_orig,
            "per_class_shuf": vit_pc_shuf,
        },
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Generate visual graphs
    plot_training_curves(cnn_hist, vit_hist, ASSETS_DIR / "training_curves.png")
    plot_accuracy_comparison(results, ASSETS_DIR / "accuracy_comparison.png")
    plot_patch_shuffle_samples(test_orig, test_shuf, cnn, vit, device, ASSETS_DIR / "patch_shuffle_samples.png")
    plot_per_class_accuracy(results, ASSETS_DIR / "per_class_accuracy.png")

    print("\n" + "=" * 72)
    print(f"{'Evaluation Metric':<38} | {'Model A (CNN)':>13} | {'Model B (ViT)':>13}")
    print("-" * 72)
    print(f"{'Total Trainable Parameters':<38} | {cnn_params:>13,} | {vit_params:>13,}")
    print(f"{'Training Time (10 Epochs, s)':<38} | {cnn_time:>12.2f}s | {vit_time:>12.2f}s")
    print(f"{'Accuracy on Original Test Set (%)':<38} | {cnn_orig_acc:>12.2f}% | {vit_orig_acc:>12.2f}%")
    print(f"{'Accuracy on Patch-Shuffled Set (%)':<38} | {cnn_shuf_acc:>12.2f}% | {vit_shuf_acc:>12.2f}%")
    print(f"{'Accuracy Drop (Delta %)':<38} | {cnn_orig_acc - cnn_shuf_acc:>12.2f}% | {vit_orig_acc - vit_shuf_acc:>12.2f}%")
    print("=" * 72)


if __name__ == "__main__":
    main()
