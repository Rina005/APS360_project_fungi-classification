"""
Evaluate models on iNaturalist external test set.

Usage:
  python eval_inat.py
"""

import json
import os
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import classification_report, roc_auc_score

from dataset import MushroomDataset
from mushroom_model import MushroomMultiModal


class INatDataset(Dataset):
    """Dataset for iNaturalist downloaded images."""

    def __init__(self, metadata_csv, img_dir, transform, label_encoders):
        self.img_dir = img_dir
        self.transform = transform
        self.species_map = label_encoders['species']

        # Load metadata and filter to known species
        self.samples = []
        with open(metadata_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                species = row['species']
                if species in self.species_map:
                    filepath = os.path.join(img_dir, row['filename'])
                    if os.path.exists(filepath):
                        month_raw = row.get('month', '')
                        if month_raw and month_raw.strip():
                            month = float(month_raw) / 12.0
                        else:
                            month = -1.0  # sentinel: no month available
                        self.samples.append((filepath, self.species_map[species], month))

        print(f"Loaded {len(self.samples)} valid samples from iNaturalist")
        months_available = sum(1 for _, _, m in self.samples if m >= 0)
        print(f"  Month info available for {months_available}/{len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label, month = self.samples[idx]
        image = Image.open(filepath).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label, month


def inat_collate(batch):
    images, labels, months = zip(*batch)
    return torch.stack(images), torch.tensor(labels, dtype=torch.long), torch.tensor(months, dtype=torch.float)


def evaluate_cnn(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels, _ in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            with torch.amp.autocast('cuda'):
                outputs = model(images)
            probs = F.softmax(outputs.float(), dim=1)
            _, preds = outputs.max(1)
            all_preds.append(preds.cpu())
            all_labels.append(labels)
            all_probs.append(probs.cpu())

    return (torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_probs).numpy())


def evaluate_multimodal(model, loader, device):
    """Evaluate ViT+metadata model image-only (metadata=None, zero vector)."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels, _ in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            with torch.amp.autocast('cuda'):
                outputs = model(images, metadata=None)
            probs = F.softmax(outputs.float(), dim=1)
            _, preds = outputs.max(1)
            all_preds.append(preds.cpu())
            all_labels.append(labels)
            all_probs.append(probs.cpu())

    return (torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_probs).numpy())


def compute_metrics(preds, labels, probs, num_classes, class_names):
    """Compute accuracy, ROC-AUC, and classification report."""
    acc = (preds == labels).mean()

    try:
        present = np.unique(labels)
        probs_present = probs[:, present]
        probs_present = probs_present / probs_present.sum(axis=1, keepdims=True)
        labels_remapped = np.searchsorted(present, labels)
        roc_auc = roc_auc_score(labels_remapped, probs_present,
                                multi_class='ovr', average='macro')
    except ValueError:
        roc_auc = None

    all_labels_list = list(range(num_classes))
    report = classification_report(labels, preds, labels=all_labels_list,
                                   target_names=class_names,
                                   output_dict=True, zero_division=0)
    return acc, roc_auc, report


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Get label encoders from training data
    train_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Train.csv'
    train_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/train/300p'

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Build label encoders
    train_ds = MushroomDataset(train_csv, train_img_dir, val_transform)
    label_encoders = train_ds.label_encoders
    num_classes = len(label_encoders['species'])
    class_names = [None] * num_classes
    for name, idx in label_encoders['species'].items():
        class_names[idx] = name

    # Load iNaturalist dataset (prefer enriched metadata with month info)
    inat_dir = 'inat_eval_data'
    enriched_csv = os.path.join(inat_dir, 'metadata_enriched.csv')
    plain_csv = os.path.join(inat_dir, 'metadata.csv')
    inat_csv = enriched_csv if os.path.exists(enriched_csv) else plain_csv
    print(f"Using metadata: {inat_csv}")
    inat_ds = INatDataset(inat_csv, inat_dir, val_transform, label_encoders)
    inat_loader = DataLoader(inat_ds, batch_size=64, shuffle=False,
                             num_workers=4, pin_memory=True,
                             collate_fn=inat_collate)

    # Models to evaluate
    experiments = []

    # 1. EfficientNet-B3 baseline
    if os.path.exists('best_baseline_cnn.pth'):
        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        model.load_state_dict(torch.load('best_baseline_cnn.pth', map_location=device))
        model = model.to(device)
        experiments.append(('EfficientNet-B3 (baseline)', model, 'cnn'))

    # 2. ViT+metadata CE (original)
    if os.path.exists('best_model.pth'):
        model = MushroomMultiModal(num_classes=num_classes)
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        model = model.to(device)
        experiments.append(('ViT+metadata + CE', model, 'multimodal'))

    # 3. ViT+metadata Focal
    if os.path.exists('vit_focal_best.pth'):
        model = MushroomMultiModal(num_classes=num_classes)
        model.load_state_dict(torch.load('vit_focal_best.pth', map_location=device))
        model = model.to(device)
        experiments.append(('ViT+metadata + Focal', model, 'multimodal'))

    # 4. ViT+metadata Label Smoothing
    if os.path.exists('vit_ls_best.pth'):
        model = MushroomMultiModal(num_classes=num_classes)
        model.load_state_dict(torch.load('vit_ls_best.pth', map_location=device))
        model = model.to(device)
        experiments.append(('ViT+metadata + Label Smoothing', model, 'multimodal'))

    print(f"\nEvaluating {len(experiments)} models on {len(inat_ds)} iNaturalist images\n")

    results = {}
    for name, model, model_type in experiments:
        print(f"\n{'=' * 50}")
        print(f"Model: {name}")
        print('=' * 50)

        if model_type == 'cnn':
            preds, labels, probs = evaluate_cnn(model, inat_loader, device)
        else:
            preds, labels, probs = evaluate_multimodal(model, inat_loader, device)

        acc, roc_auc, report = compute_metrics(preds, labels, probs,
                                                num_classes, class_names)

        roc_str = f"{roc_auc:.4f}" if roc_auc is not None else "N/A"
        print(f"  Accuracy: {acc:.4f}")
        print(f"  ROC-AUC:  {roc_str}")
        print(f"  Macro P:  {report['macro avg']['precision']:.4f}")
        print(f"  Macro R:  {report['macro avg']['recall']:.4f}")
        print(f"  Macro F1: {report['macro avg']['f1-score']:.4f}")

        results[name] = {
            'accuracy': float(acc),
            'roc_auc': float(roc_auc) if roc_auc is not None else None,
            'macro_precision': report['macro avg']['precision'],
            'macro_recall': report['macro avg']['recall'],
            'macro_f1': report['macro avg']['f1-score'],
            'report': report,
        }

    # Print comparison table
    print(f"\n{'=' * 80}")
    print("iNaturalist External Evaluation Summary")
    print('=' * 80)
    header = f"{'Model':<40} {'Acc':>7} {'ROC-AUC':>9} {'F1':>7}"
    print(header)
    print('-' * len(header))
    for name, r in results.items():
        roc = f"{r['roc_auc']:.4f}" if r['roc_auc'] is not None else 'N/A'
        print(f"{name:<40} {r['accuracy']:>7.4f} {roc:>9} {r['macro_f1']:>7.4f}")

    # Save results
    output_file = 'inat_eval_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {output_file}")
