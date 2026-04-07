import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import classification_report, roc_auc_score

from dataset import MushroomDataset
from mushroom_model import MushroomMultiModal


class FocalLoss(nn.Module):
    """Focal Loss without alpha (no class weighting), only gamma."""

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        targets_one_hot = F.one_hot(targets, logits.size(1)).float()
        p_t = (probs * targets_one_hot).sum(dim=1)
        log_p_t = (log_probs * targets_one_hot).sum(dim=1)
        focal_weight = (1.0 - p_t) ** self.gamma
        loss = -focal_weight * log_p_t
        return loss.mean()


def collate_fn(batch):
    """Custom collate to stack metadata dicts into batched tensors."""
    images, metadatas, labels = zip(*batch)

    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.long)

    metadata_batch = {}
    for key in metadatas[0].keys():
        metadata_batch[key] = torch.stack([m[key] for m in metadatas])

    return images, metadata_batch, labels


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, metadata, labels in tqdm(loader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)
        metadata = {k: v.to(device) for k, v in metadata.items()}

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=scaler is not None):
            outputs = model(images, metadata)
            loss = criterion(outputs, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion, device, use_amp=False):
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

            with torch.amp.autocast('cuda', enabled=use_amp):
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


def compute_metrics(all_preds, all_labels, all_probs):
    """Compute macro ROC-AUC over classes present in val set."""
    try:
        present = np.unique(all_labels)
        if len(present) > 1:
            probs_present = all_probs[:, present]
            probs_present = probs_present / probs_present.sum(axis=1, keepdims=True)
            labels_remapped = np.searchsorted(present, all_labels)
            roc_auc = roc_auc_score(labels_remapped, probs_present,
                                    multi_class='ovr', average='macro')
        else:
            roc_auc = float('nan')
    except ValueError:
        roc_auc = float('nan')
    return roc_auc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--loss', choices=['ce', 'focal', 'label_smoothing'],
                        default='ce')
    parser.add_argument('--gamma', type=float, default=2.0)
    parser.add_argument('--label_smoothing', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--output_prefix', type=str, default=None)
    args = parser.parse_args()

    if args.output_prefix is None:
        args.output_prefix = f'vit_{args.loss}'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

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

    # --- Dataset and DataLoader ---
    train_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Train.csv'
    val_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Val.csv'
    train_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/train/300p'
    val_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/val/300p'

    train_ds = MushroomDataset(train_csv, train_img_dir, train_transform)
    val_ds = MushroomDataset(val_csv, val_img_dir, val_transform,
                             label_encoders=train_ds.label_encoders)

    num_classes = len(train_ds.label_encoders['species'])
    class_names = [None] * num_classes
    for name, idx in train_ds.label_encoders['species'].items():
        class_names[idx] = name

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=collate_fn)

    # --- Model ---
    model = MushroomMultiModal(num_classes=num_classes).to(device)

    # --- Loss ---
    if args.loss == 'focal':
        criterion = FocalLoss(gamma=args.gamma)
        print(f"Using Focal Loss (gamma={args.gamma}, no alpha)")
    elif args.loss == 'label_smoothing':
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        print(f"Using CrossEntropyLoss with label_smoothing={args.label_smoothing}")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Using CrossEntropyLoss")

    # --- Optimizer (differential lr) ---
    optimizer = torch.optim.Adam([
        {'params': model.image_branch.parameters(), 'lr': 1e-5},
        {'params': model.metadata_branch.parameters(), 'lr': 1e-3},
        {'params': model.classifier.parameters(), 'lr': 1e-3},
        {'params': model.habitat_embed.parameters(), 'lr': 1e-3},
        {'params': model.substrate_embed.parameters(), 'lr': 1e-3},
        {'params': model.meta_substrate_embed.parameters(), 'lr': 1e-3},
    ])

    total_epochs = args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    # --- AMP scaler ---
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    print(f"AMP: {'enabled' if use_amp else 'disabled'}, batch_size: {args.batch_size}")

    # --- Training loop ---
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [],
               'roc_auc': []}

    for epoch in range(total_epochs):
        print(f"\nEpoch {epoch+1}/{total_epochs}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        print(f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}")

        val_loss, val_acc, preds, labels, probs = validate(model, val_loader, criterion, device, use_amp)
        roc_auc = compute_metrics(preds, labels, probs)
        print(f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.4f}  ROC-AUC: {roc_auc:.4f}")

        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['roc_auc'].append(roc_auc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'{args.output_prefix}_best.pth')
            print(f"Saved best model with val acc: {val_acc:.4f}")

    # --- Final evaluation ---
    print("\n" + "=" * 60)
    print("Final evaluation with best model")
    print("=" * 60)

    model.load_state_dict(torch.load(f'{args.output_prefix}_best.pth',
                                     map_location=device))
    val_loss, val_acc, preds, labels, probs = validate(model, val_loader, criterion, device)
    roc_auc = compute_metrics(preds, labels, probs)

    print(f"\nFinal Val Acc: {val_acc:.4f}")
    print(f"Final Macro ROC-AUC: {roc_auc:.4f}")

    all_labels_list = list(range(num_classes))
    print("\nPer-class metrics:")
    print(classification_report(labels, preds, labels=all_labels_list,
                                target_names=class_names, zero_division=0))

    report = classification_report(labels, preds, labels=all_labels_list,
                                   target_names=class_names,
                                   output_dict=True, zero_division=0)

    # Save results
    results = {
        'config': vars(args),
        'history': history,
        'final_val_acc': val_acc,
        'final_roc_auc': roc_auc,
        'final_report': report,
    }
    with open(f'{args.output_prefix}_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output_prefix}_results.json")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.4f}")
