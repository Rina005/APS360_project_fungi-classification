"""
Staged fine-tuning for ViT + Metadata mushroom classifier.

Supports:
  - Two-stage training (frozen ViT -> partial unfreeze)
  - Focal Loss with per-class alpha weighting
  - MixUp augmentation
  - Per-class precision/recall/F1 and macro ROC-AUC evaluation

Usage examples:
  # Stage 1 + Stage 2 with CE loss (baseline staged)
  python train_staged.py --loss ce

  # Stage 1 + Stage 2 with Focal Loss
  python train_staged.py --loss focal --gamma 2.0

  # With MixUp
  python train_staged.py --loss focal --gamma 2.0 --mixup --mixup_alpha 0.2
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import classification_report, roc_auc_score
import pandas as pd

from dataset import MushroomDataset
from mushroom_model import MushroomMultiModal


# ──────────────────────────────────────────────
# Focal Loss
# ──────────────────────────────────────────────
class FocalLoss(nn.Module):
    """Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)"""

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        # alpha: per-class weight tensor of shape (num_classes,), or None
        if alpha is not None:
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None

    def forward(self, logits, targets):
        # logits: (B, C), targets: (B,)
        log_probs = F.log_softmax(logits, dim=1)           # (B, C)
        probs = torch.exp(log_probs)                        # (B, C)

        # Gather p_t and log(p_t) for the correct class
        targets_one_hot = F.one_hot(targets, logits.size(1)).float()  # (B, C)
        p_t = (probs * targets_one_hot).sum(dim=1)          # (B,)
        log_p_t = (log_probs * targets_one_hot).sum(dim=1)  # (B,)

        # Focal weight
        focal_weight = (1.0 - p_t) ** self.gamma            # (B,)

        loss = -focal_weight * log_p_t                       # (B,)

        # Per-class alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha[targets]                    # (B,)
            loss = alpha_t * loss

        return loss.mean()


# ──────────────────────────────────────────────
# MixUp
# ──────────────────────────────────────────────
def mixup_data(images, metadata, labels, alpha=0.2):
    """Apply MixUp to a batch. Returns mixed inputs and pair of targets with lambda."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)

    mixed_images = lam * images + (1 - lam) * images[index]
    mixed_metadata = {}
    for k, v in metadata.items():
        if v.dtype == torch.float:
            mixed_metadata[k] = lam * v + (1 - lam) * v[index]
        else:
            # Categorical: keep original (can't interpolate discrete indices)
            mixed_metadata[k] = v

    return mixed_images, mixed_metadata, labels, labels[index], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute loss for MixUp: weighted sum of losses for both targets."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ──────────────────────────────────────────────
# Collate
# ──────────────────────────────────────────────
def collate_fn(batch):
    images, metadatas, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.long)
    metadata_batch = {}
    for key in metadatas[0].keys():
        metadata_batch[key] = torch.stack([m[key] for m in metadatas])
    return images, metadata_batch, labels


# ──────────────────────────────────────────────
# Freeze / Unfreeze helpers
# ──────────────────────────────────────────────
def freeze_vit(model):
    """Freeze all ViT (image_branch) parameters."""
    for param in model.image_branch.parameters():
        param.requires_grad = False


def unfreeze_vit_last_n_blocks(model, n=4):
    """Unfreeze the last n transformer blocks + final layer norm of ViT."""
    encoder = model.image_branch.encoder
    num_layers = len(encoder.layers)
    # Unfreeze last n blocks
    for i in range(num_layers - n, num_layers):
        for param in encoder.layers[i].parameters():
            param.requires_grad = True
    # Unfreeze final layer norm
    for param in encoder.ln.parameters():
        param.requires_grad = True


def get_trainable_params_info(model):
    """Print trainable vs frozen parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


# ──────────────────────────────────────────────
# Training and validation loops
# ──────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device,
                    use_mixup=False, mixup_alpha=0.2):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, metadata, labels in tqdm(loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)
        metadata = {k: v.to(device) for k, v in metadata.items()}

        optimizer.zero_grad()

        if use_mixup:
            images, metadata, targets_a, targets_b, lam = mixup_data(
                images, metadata, labels, mixup_alpha)
            outputs = model(images, metadata)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            # Accuracy: count as correct if prediction matches either target
            _, preds = outputs.max(1)
            correct += (lam * preds.eq(targets_a).float()
                        + (1 - lam) * preds.eq(targets_b).float()).sum().item()
        else:
            outputs = model(images, metadata)
            loss = criterion(outputs, labels)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total += images.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    """Validate and collect predictions for metrics."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, metadata, labels in tqdm(loader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            metadata = {k: v.to(device) for k, v in metadata.items()}

            outputs = model(images, metadata)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += images.size(0)

            probs = F.softmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    return total_loss / total, correct / total, all_preds, all_labels, all_probs


def compute_metrics(all_preds, all_labels, all_probs, class_names=None):
    """Compute per-class precision/recall/F1 and macro ROC-AUC."""
    # Per-class metrics
    num_classes = all_probs.shape[1]
    all_labels_list = list(range(num_classes))
    report = classification_report(
        all_labels, all_preds,
        labels=all_labels_list,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    # Macro ROC-AUC (one-vs-rest)
    try:
        present = np.unique(all_labels)
        if len(present) > 1:
            probs_present = all_probs[:, present]
            probs_present = probs_present / probs_present.sum(axis=1, keepdims=True)
            labels_remapped = np.searchsorted(present, all_labels)
            roc_auc = roc_auc_score(
                labels_remapped, probs_present,
                multi_class='ovr', average='macro'
            )
        else:
            roc_auc = float('nan')
    except ValueError:
        roc_auc = float('nan')

    return report, roc_auc


# ──────────────────────────────────────────────
# Compute class weights for Focal Loss alpha
# ──────────────────────────────────────────────
def compute_class_weights(dataset, num_classes):
    """Compute inverse-frequency alpha weights for each class."""
    labels = []
    for i in range(len(dataset)):
        _, _, label = dataset[i]
        labels.append(label)
    labels = np.array(labels)

    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1.0)  # avoid division by zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes  # normalize so mean=1
    return torch.tensor(weights, dtype=torch.float32)


def compute_class_weights_fast(csv_file, label_encoders):
    """Compute inverse-frequency alpha weights from CSV directly (faster)."""
    df = pd.read_csv(csv_file)
    species_map = label_encoders['species']
    num_classes = len(species_map)

    counts = np.zeros(num_classes, dtype=float)
    for species, idx in species_map.items():
        n = (df['species'] == species).sum()
        counts[idx] = max(n, 1.0)

    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes  # normalize so mean=1
    return torch.tensor(weights, dtype=torch.float32)


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--loss', choices=['ce', 'focal'], default='ce')
    parser.add_argument('--gamma', type=float, default=2.0)
    parser.add_argument('--mixup', action='store_true')
    parser.add_argument('--mixup_alpha', type=float, default=0.2)
    parser.add_argument('--stage1_epochs', type=int, default=10)
    parser.add_argument('--stage2_epochs', type=int, default=15)
    parser.add_argument('--unfreeze_blocks', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--output_prefix', type=str, default='staged')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Config: loss={args.loss}, gamma={args.gamma}, "
          f"mixup={args.mixup}, mixup_alpha={args.mixup_alpha}")
    print(f"Stages: {args.stage1_epochs} + {args.stage2_epochs} epochs, "
          f"unfreeze last {args.unfreeze_blocks} blocks")

    # --- Transforms ---
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # --- Paths ---
    train_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Train.csv'
    val_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Val.csv'
    train_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/train/300p'
    val_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/val/300p'

    # --- Dataset ---
    train_ds = MushroomDataset(train_csv, train_img_dir, train_transform)
    val_ds = MushroomDataset(val_csv, val_img_dir, val_transform,
                             label_encoders=train_ds.label_encoders)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_fn)

    num_classes = len(train_ds.label_encoders['species'])
    class_names = [None] * num_classes
    for name, idx in train_ds.label_encoders['species'].items():
        class_names[idx] = name
    print(f"Number of classes: {num_classes}")

    # --- Model ---
    model = MushroomMultiModal(num_classes=num_classes).to(device)

    # --- Loss ---
    if args.loss == 'focal':
        print("Computing class weights for Focal Loss alpha...")
        alpha_weights = compute_class_weights_fast(train_csv, train_ds.label_encoders)
        alpha_weights = alpha_weights.to(device)
        criterion = FocalLoss(gamma=args.gamma, alpha=alpha_weights)
        print(f"Focal Loss: gamma={args.gamma}, alpha range="
              f"[{alpha_weights.min():.4f}, {alpha_weights.max():.4f}]")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using CrossEntropyLoss")

    # ══════════════════════════════════════════
    # STAGE 1: Freeze ViT, train head + metadata
    # ══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("STAGE 1: Frozen ViT — training metadata encoder + classifier")
    print("=" * 60)

    freeze_vit(model)
    get_trainable_params_info(model)

    # Only pass trainable parameters to optimizer
    stage1_params = [p for p in model.parameters() if p.requires_grad]
    optimizer1 = torch.optim.Adam(stage1_params, lr=1e-3)

    history_stage1 = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'roc_auc': []
    }
    best_val_loss = float('inf')
    patience = 3
    patience_counter = 0

    for epoch in range(args.stage1_epochs):
        print(f"\n[Stage 1] Epoch {epoch+1}/{args.stage1_epochs}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer1, device,
            use_mixup=args.mixup, mixup_alpha=args.mixup_alpha)
        print(f"  Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}")

        val_loss, val_acc, preds, labels, probs = validate(
            model, val_loader, criterion, device)
        _, roc_auc = compute_metrics(preds, labels, probs, class_names)
        print(f"  Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  "
              f"ROC-AUC: {roc_auc:.4f}")

        history_stage1['train_loss'].append(train_loss)
        history_stage1['train_acc'].append(train_acc)
        history_stage1['val_loss'].append(val_loss)
        history_stage1['val_acc'].append(val_acc)
        history_stage1['roc_auc'].append(roc_auc)

        # Early stopping on val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), f'{args.output_prefix}_stage1_best.pth')
            print(f"  Saved stage 1 best (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1} (patience={patience})")
                break

    # Load best stage 1 checkpoint before proceeding
    model.load_state_dict(torch.load(f'{args.output_prefix}_stage1_best.pth',
                                     map_location=device))
    print(f"\nStage 1 complete. Best val_loss: {best_val_loss:.4f}")

    # ══════════════════════════════════════════
    # STAGE 2: Unfreeze last N ViT blocks, fine-tune
    # ══════════════════════════════════════════
    print("\n" + "=" * 60)
    print(f"STAGE 2: Unfreeze last {args.unfreeze_blocks} ViT blocks — fine-tuning")
    print("=" * 60)

    unfreeze_vit_last_n_blocks(model, n=args.unfreeze_blocks)
    get_trainable_params_info(model)

    # Param groups: unfrozen ViT blocks at low lr, rest at medium lr
    vit_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'image_branch' in name:
            vit_params.append(param)
        else:
            head_params.append(param)

    optimizer2 = torch.optim.Adam([
        {'params': vit_params, 'lr': 1e-5},
        {'params': head_params, 'lr': 1e-4},
    ])
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer2, T_max=args.stage2_epochs)

    history_stage2 = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'roc_auc': []
    }
    best_val_acc = 0.0

    for epoch in range(args.stage2_epochs):
        print(f"\n[Stage 2] Epoch {epoch+1}/{args.stage2_epochs}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer2, device,
            use_mixup=args.mixup, mixup_alpha=args.mixup_alpha)
        print(f"  Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}")

        val_loss, val_acc, preds, labels, probs = validate(
            model, val_loader, criterion, device)
        report, roc_auc = compute_metrics(preds, labels, probs, class_names)
        print(f"  Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  "
              f"ROC-AUC: {roc_auc:.4f}")

        scheduler2.step()

        history_stage2['train_loss'].append(train_loss)
        history_stage2['train_acc'].append(train_acc)
        history_stage2['val_loss'].append(val_loss)
        history_stage2['val_acc'].append(val_acc)
        history_stage2['roc_auc'].append(roc_auc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'{args.output_prefix}_best.pth')
            print(f"  Saved best model (val_acc={val_acc:.4f})")

    print(f"\nStage 2 complete. Best val_acc: {best_val_acc:.4f}")

    # ══════════════════════════════════════════
    # Final evaluation on best model
    # ══════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Final evaluation with best model")
    print("=" * 60)

    model.load_state_dict(torch.load(f'{args.output_prefix}_best.pth',
                                     map_location=device))
    val_loss, val_acc, preds, labels, probs = validate(
        model, val_loader, criterion, device)
    report, roc_auc = compute_metrics(preds, labels, probs, class_names)

    print(f"\nFinal Val Acc: {val_acc:.4f}")
    print(f"Final Macro ROC-AUC: {roc_auc:.4f}")
    print("\nPer-class metrics (classification report):")
    print(classification_report(labels, preds, labels=list(range(num_classes)),
                                target_names=class_names, zero_division=0))

    # ══════════════════════════════════════════
    # Save all results
    # ══════════════════════════════════════════
    results = {
        'config': vars(args),
        'stage1_history': history_stage1,
        'stage2_history': history_stage2,
        'final_val_acc': val_acc,
        'final_roc_auc': roc_auc,
        'final_report': report,
    }

    output_file = f'{args.output_prefix}_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {output_file}")


if __name__ == '__main__':
    main()
