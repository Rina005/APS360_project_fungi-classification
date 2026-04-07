"""
Evaluate all models on the official FungiTastic-Mini test set.

Usage:
  python eval_test.py
"""

import json
import os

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
    with torch.no_grad():
        for images, metadata, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            metadata = {k: v.to(device) for k, v in metadata.items()}
            with torch.amp.autocast('cuda'):
                outputs = model(images, metadata)
            probs = F.softmax(outputs.float(), dim=1)
            _, preds = outputs.max(1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())
    return (torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_probs).numpy())


def evaluate_cnn(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            with torch.amp.autocast('cuda'):
                outputs = model(images)
            probs = F.softmax(outputs.float(), dim=1)
            _, preds = outputs.max(1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs.cpu())
    return (torch.cat(all_preds).numpy(),
            torch.cat(all_labels).numpy(),
            torch.cat(all_probs).numpy())


def compute_metrics(preds, labels, probs, num_classes, class_names):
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

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Paths
    train_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Train.csv'
    test_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Test.csv'
    train_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/train/300p'
    test_img_dir = 'FungiTastic/images/FungiTastic-Mini/FungiTastic-Mini/test/300p'

    # Build label encoders from training data
    train_ds = MushroomDataset(train_csv, train_img_dir, val_transform)
    test_ds = MushroomDataset(test_csv, test_img_dir, val_transform,
                              label_encoders=train_ds.label_encoders)

    num_classes = len(train_ds.label_encoders['species'])
    class_names = [None] * num_classes
    for name, idx in train_ds.label_encoders['species'].items():
        class_names[idx] = name

    print(f"Test set: {len(test_ds)} samples, {num_classes} classes")

    # DataLoaders
    test_loader_mm = DataLoader(test_ds, batch_size=64, shuffle=False,
                                num_workers=4, pin_memory=True,
                                collate_fn=collate_multimodal)
    test_loader_cnn = DataLoader(test_ds, batch_size=64, shuffle=False,
                                 num_workers=4, pin_memory=True,
                                 collate_fn=collate_cnn)

    # Models to evaluate
    experiments = []

    if os.path.exists('best_baseline_cnn.pth'):
        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        model.load_state_dict(torch.load('best_baseline_cnn.pth', map_location=device))
        model = model.to(device)
        experiments.append(('EfficientNet-B3 (baseline)', model, 'cnn'))

    if os.path.exists('best_model.pth'):
        model = MushroomMultiModal(num_classes=num_classes)
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        model = model.to(device)
        experiments.append(('ViT+metadata + CE', model, 'multimodal'))

    if os.path.exists('vit_focal_best.pth'):
        model = MushroomMultiModal(num_classes=num_classes)
        model.load_state_dict(torch.load('vit_focal_best.pth', map_location=device))
        model = model.to(device)
        experiments.append(('ViT+metadata + Focal', model, 'multimodal'))

    if os.path.exists('vit_ls_best.pth'):
        model = MushroomMultiModal(num_classes=num_classes)
        model.load_state_dict(torch.load('vit_ls_best.pth', map_location=device))
        model = model.to(device)
        experiments.append(('ViT+metadata + Label Smoothing', model, 'multimodal'))

    print(f"\nEvaluating {len(experiments)} models on test set\n")

    results = {}
    for name, model, model_type in experiments:
        print(f"\n{'=' * 50}")
        print(f"Model: {name}")
        print('=' * 50)

        loader = test_loader_cnn if model_type == 'cnn' else test_loader_mm
        if model_type == 'cnn':
            preds, labels, probs = evaluate_cnn(model, loader, device)
        else:
            preds, labels, probs = evaluate_multimodal(model, loader, device)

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

    # Print summary table
    print(f"\n{'=' * 80}")
    print("Test Set Evaluation Summary")
    print('=' * 80)
    header = f"{'Model':<40} {'Acc':>7} {'ROC-AUC':>9} {'Prec':>7} {'Recall':>7} {'F1':>7}"
    print(header)
    print('-' * len(header))
    for name, r in results.items():
        roc = f"{r['roc_auc']:.4f}" if r['roc_auc'] is not None else 'N/A'
        print(f"{name:<40} {r['accuracy']:>7.4f} {roc:>9} "
              f"{r['macro_precision']:>7.4f} {r['macro_recall']:>7.4f} "
              f"{r['macro_f1']:>7.4f}")

    output_file = 'test_eval_results.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {output_file}")
