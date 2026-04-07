"""
Evaluate a saved model checkpoint.
Supports both MushroomMultiModal (ViT+metadata) and EfficientNet-B3 (CNN baseline).

Usage:
  python eval_model.py best_model.pth              # ViT+metadata
  python eval_model.py best_baseline_cnn.pth --cnn  # EfficientNet-B3
"""

import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, models
from tqdm import tqdm
from sklearn.metrics import classification_report, roc_auc_score

from dataset import MushroomDataset
from mushroom_model import MushroomMultiModal


def collate_multimodal(batch):
    images, metadatas, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.long)
    metadata_batch = {}
    for key in metadatas[0].keys():
        metadata_batch[key] = torch.stack([m[key] for m in metadatas])
    return images, metadata_batch, labels


def collate_cnn(batch):
    images, _, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels, dtype=torch.long)
    return images, labels


def evaluate_multimodal(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    correct, total = 0, 0

    with torch.no_grad():
        for images, metadata, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            metadata = {k: v.to(device) for k, v in metadata.items()}

            outputs = model(images, metadata)
            probs = F.softmax(outputs, dim=1)
            _, preds = outputs.max(1)

            correct += preds.eq(labels).sum().item()
            total += images.size(0)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()
    return correct / total, all_preds, all_labels, all_probs


def evaluate_cnn(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            _, preds = outputs.max(1)

            correct += preds.eq(labels).sum().item()
            total += images.size(0)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()
    return correct / total, all_preds, all_labels, all_probs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', nargs='?', default='best_model.pth')
    parser.add_argument('--cnn', action='store_true',
                        help='Evaluate EfficientNet-B3 CNN baseline')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Evaluating: {args.checkpoint} ({'CNN' if args.cnn else 'ViT+metadata'})")

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Train.csv'
    val_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Val.csv'
    val_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/val/300p'

    train_ds = MushroomDataset(train_csv, val_img_dir, val_transform)
    val_ds = MushroomDataset(val_csv, val_img_dir, val_transform,
                             label_encoders=train_ds.label_encoders)

    num_classes = len(train_ds.label_encoders['species'])
    class_names = [None] * num_classes
    for name, idx in train_ds.label_encoders['species'].items():
        class_names[idx] = name

    if args.cnn:
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False,
                                num_workers=4, collate_fn=collate_cnn)
        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        model = model.to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        acc, preds, labels, probs = evaluate_cnn(model, val_loader, device)
    else:
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False,
                                num_workers=4, collate_fn=collate_multimodal)
        model = MushroomMultiModal(num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        acc, preds, labels, probs = evaluate_multimodal(model, val_loader, device)

    print(f"\nOverall Accuracy: {acc:.4f}")

    try:
        # Filter to only classes present in val set
        present = np.unique(labels)
        # Mask samples to only those belonging to present classes
        mask = np.isin(labels, present)
        # Re-normalize probs over present classes so they sum to 1
        probs_present = probs[np.ix_(mask, present)]
        probs_present = probs_present / probs_present.sum(axis=1, keepdims=True)
        labels_remapped = np.searchsorted(present, labels[mask])
        roc_auc = roc_auc_score(labels_remapped, probs_present,
                                multi_class='ovr', average='macro')
        print(f"Macro ROC-AUC: {roc_auc:.4f} (over {len(present)} classes)")
    except ValueError as e:
        roc_auc = None
        print(f"ROC-AUC failed: {e}")

    all_labels_list = list(range(num_classes))
    print("\nPer-class metrics:")
    print(classification_report(labels, preds, labels=all_labels_list,
                                target_names=class_names, zero_division=0))

    report = classification_report(labels, preds, labels=all_labels_list,
                                   target_names=class_names,
                                   output_dict=True, zero_division=0)
    output_file = args.checkpoint.replace('.pth', '_eval.json')
    with open(output_file, 'w') as f:
        json.dump({
            'checkpoint': args.checkpoint,
            'model_type': 'cnn' if args.cnn else 'vit_metadata',
            'accuracy': acc,
            'roc_auc': roc_auc,
            'report': report,
        }, f, indent=2, default=str)
    print(f"\nSaved to {output_file}")
