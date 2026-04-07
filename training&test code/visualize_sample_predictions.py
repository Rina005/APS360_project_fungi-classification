import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms, models

from mushroom_model import MushroomMultiModal

SPECIAL_REPORT_KEYS = {'accuracy', 'macro avg', 'weighted avg'}


class INatSampleDataset(torch.utils.data.Dataset):
    def __init__(self, metadata_csv, img_dir, transform, label_encoders):
        self.img_dir = img_dir
        self.transform = transform
        self.label_encoders = label_encoders
        self.species_map = label_encoders['species']
        self.samples = []

        with open(metadata_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                species = row['species']
                if species not in self.species_map:
                    continue
                filename = row['filename']
                filepath = os.path.join(img_dir, filename)
                if os.path.exists(filepath):
                    self.samples.append((filepath, self.species_map[species], species))

        print(f'Loaded {len(self.samples)} iNaturalist samples from {metadata_csv}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, species = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label, species, path


def load_label_encoders(report_file):
    with open(report_file, 'r', encoding='utf-8') as f:
        report = json.load(f)['report']
    class_names = [name for name in report if name not in SPECIAL_REPORT_KEYS]
    class_names = sorted(class_names)
    return {'species': {name: idx for idx, name in enumerate(class_names)}}, class_names


def load_model(checkpoint_path, num_classes, device):
    state = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']

    if isinstance(state, dict):
        first_key = next(iter(state.keys()))
        if first_key.startswith('image_branch.') or first_key.startswith('classifier.'):
            model = MushroomMultiModal(num_classes=num_classes)
            model.load_state_dict(state)
            return model.to(device), True
        elif first_key.startswith('features.'):
            model = models.efficientnet_b3(weights=None)
            model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
            model.load_state_dict(state)
            return model.to(device), False

    raise RuntimeError('Unknown checkpoint format: cannot load model from checkpoint')


def get_predictions(model, loader, device, is_multimodal, max_samples=1000):
    model.eval()
    results = []
    with torch.no_grad():
        for batch in loader:
            images, labels, species_names, paths = batch
            images = images.to(device)
            if is_multimodal:
                outputs = model(images, metadata=None)
            else:
                outputs = model(images)
            probs = F.softmax(outputs.float(), dim=1)
            preds = probs.argmax(dim=1)
            top_probs = probs[torch.arange(probs.shape[0]), preds].cpu().numpy()
            for pred, label, prob, species, path in zip(preds.cpu().numpy(), labels.numpy(), top_probs, species_names, paths):
                results.append({
                    'path': path,
                    'true_label': label,
                    'true_species': species,
                    'pred_label': int(pred),
                    'prob': float(prob),
                    'correct': int(pred == label),
                })
            if len(results) >= max_samples:
                break
    return results


def plot_samples(samples, class_names, output_file, title):
    n = len(samples)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten() if isinstance(axes, (np.ndarray, list)) else [axes]

    for ax, sample in zip(axes, samples):
        image = Image.open(sample['path']).convert('RGB')
        ax.imshow(image)
        ax.axis('off')
        pred_name = class_names[sample['pred_label']] if sample['pred_label'] < len(class_names) else 'unknown'
        sample_title = f"True: {sample['true_species']}\nPred: {pred_name} ({sample['prob']:.2f})"
        ax.set_title(sample_title, fontsize=10)

    for ax in axes[len(samples):]:
        ax.axis('off')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_file, dpi=150)
    plt.close(fig)
    print(f'Saved visualization to {output_file}')


def select_samples(results, num_correct=4, num_incorrect=4):
    correct = [r for r in results if r['correct']][:num_correct]
    incorrect = sorted([r for r in results if not r['correct']], key=lambda x: -x['prob'])[:num_incorrect]
    return correct + incorrect


def main():
    parser = argparse.ArgumentParser(description='Visualize sample predictions for a trained ViT model.')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the model checkpoint (.pth) file')
    parser.add_argument('--report', type=str, default='best_model_eval.json',
                        help='JSON file containing saved class names')
    parser.add_argument('--output', type=str, default='sample_predictions.png',
                        help='Output image file path')
    parser.add_argument('--max-samples', type=int, default=1024,
                        help='Maximum number of dataset samples to evaluate before selecting examples')
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')
    if not os.path.exists(args.report):
        raise FileNotFoundError(f'Report file not found: {args.report}')

    label_encoders, class_names = load_label_encoders(args.report)
    metadata_csv = 'inat_eval_data/metadata_enriched.csv' if os.path.exists('inat_eval_data/metadata_enriched.csv') else 'inat_eval_data/metadata.csv'
    dataset = INatSampleDataset(metadata_csv, 'inat_eval_data', transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]), label_encoders)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else
        'mps' if torch.backends.mps.is_available() else
        'cpu'
    )
    print('Using device:', device)
    model, is_multimodal = load_model(args.checkpoint, num_classes=len(class_names), device=device)
    results = get_predictions(model, loader, device, is_multimodal, max_samples=args.max_samples)
    samples = select_samples(results, num_correct=4, num_incorrect=4)
    plot_samples(samples, class_names, args.output, f'Predictions for {os.path.basename(args.checkpoint)}')

if __name__ == '__main__':
    import numpy as np
    main()
