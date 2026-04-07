"""
Generate ablation table and comparison plots from experiment results.

Usage:
  python generate_ablation.py
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np


def load_result(filepath):
    """Load a result JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def generate_table():
    """Generate ablation table from all available results."""
    rows = []

    # Row 1: EfficientNet-B3 baseline
    if os.path.exists('best_baseline_cnn_eval.json'):
        r = load_result('best_baseline_cnn_eval.json')
        rows.append({
            'name': 'EfficientNet-B3 (baseline)',
            'accuracy': r['accuracy'],
            'roc_auc': r['roc_auc'],
            'macro_precision': r['report']['macro avg']['precision'],
            'macro_recall': r['report']['macro avg']['recall'],
            'macro_f1': r['report']['macro avg']['f1-score'],
        })

    # Row 2: ViT+metadata CE (original train.py)
    if os.path.exists('best_model_eval.json'):
        r = load_result('best_model_eval.json')
        rows.append({
            'name': 'ViT+metadata + CE',
            'accuracy': r['accuracy'],
            'roc_auc': r['roc_auc'],
            'macro_precision': r['report']['macro avg']['precision'],
            'macro_recall': r['report']['macro avg']['recall'],
            'macro_f1': r['report']['macro avg']['f1-score'],
        })

    # Row 3: ViT+metadata Focal (no alpha)
    if os.path.exists('vit_focal_results.json'):
        r = load_result('vit_focal_results.json')
        rows.append({
            'name': 'ViT+metadata + Focal Loss',
            'accuracy': r['final_val_acc'],
            'roc_auc': r['final_roc_auc'],
            'macro_precision': r['final_report']['macro avg']['precision'],
            'macro_recall': r['final_report']['macro avg']['recall'],
            'macro_f1': r['final_report']['macro avg']['f1-score'],
        })

    # Row 4: ViT+metadata Label Smoothing
    if os.path.exists('vit_ls_results.json'):
        r = load_result('vit_ls_results.json')
        rows.append({
            'name': 'ViT+metadata + Label Smoothing',
            'accuracy': r['final_val_acc'],
            'roc_auc': r['final_roc_auc'],
            'macro_precision': r['final_report']['macro avg']['precision'],
            'macro_recall': r['final_report']['macro avg']['recall'],
            'macro_f1': r['final_report']['macro avg']['f1-score'],
        })

    # Row 5: Staged CE (negative result)
    if os.path.exists('staged_ce_results.json'):
        r = load_result('staged_ce_results.json')
        rows.append({
            'name': 'ViT+metadata staged + CE',
            'accuracy': r['final_val_acc'],
            'roc_auc': r['final_roc_auc'],
            'macro_precision': r['final_report']['macro avg']['precision'],
            'macro_recall': r['final_report']['macro avg']['recall'],
            'macro_f1': r['final_report']['macro avg']['f1-score'],
        })

    # Row 6: Staged Focal (negative result)
    if os.path.exists('staged_focal_results.json'):
        r = load_result('staged_focal_results.json')
        rows.append({
            'name': 'ViT+metadata staged + Focal',
            'accuracy': r['final_val_acc'],
            'roc_auc': r['final_roc_auc'],
            'macro_precision': r['final_report']['macro avg']['precision'],
            'macro_recall': r['final_report']['macro avg']['recall'],
            'macro_f1': r['final_report']['macro avg']['f1-score'],
        })

    return rows


def print_table(rows):
    """Print formatted ablation table."""
    header = f"{'Model':<40} {'Acc':>7} {'ROC-AUC':>9} {'Prec':>7} {'Recall':>7} {'F1':>7}"
    print("=" * len(header))
    print("ABLATION TABLE")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for row in rows:
        roc = f"{row['roc_auc']:.4f}" if row['roc_auc'] is not None else 'N/A'
        print(f"{row['name']:<40} {row['accuracy']:>7.4f} {roc:>9} "
              f"{row['macro_precision']:>7.4f} {row['macro_recall']:>7.4f} "
              f"{row['macro_f1']:>7.4f}")
    print("=" * len(header))


def save_table_csv(rows, filepath='ablation_table.csv'):
    """Save ablation table as CSV."""
    with open(filepath, 'w') as f:
        f.write('Model,Accuracy,ROC-AUC,Macro Precision,Macro Recall,Macro F1\n')
        for row in rows:
            roc = f"{row['roc_auc']:.4f}" if row['roc_auc'] is not None else ''
            f.write(f"{row['name']},{row['accuracy']:.4f},{roc},"
                    f"{row['macro_precision']:.4f},{row['macro_recall']:.4f},"
                    f"{row['macro_f1']:.4f}\n")
    print(f"Saved to {filepath}")


def plot_accuracy_comparison(rows):
    """Bar chart comparing accuracy across models."""
    names = [r['name'] for r in rows]
    accs = [r['accuracy'] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#4CAF50' if a == max(accs) else '#2196F3' for a in accs]
    bars = ax.barh(range(len(names)), accs, color=colors)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('Validation Accuracy (%)')
    ax.set_title('Ablation Study: Model Comparison')
    ax.set_xlim(0, max(accs) + 5)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{acc:.1f}%', va='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('ablation_accuracy.png', dpi=150)
    print("Saved ablation_accuracy.png")
    plt.close()


def plot_training_curves():
    """Plot training curves for experiments that have history."""
    experiments = []

    if os.path.exists('training_history.json'):
        with open('training_history.json') as f:
            h = json.load(f)
        experiments.append(('ViT+metadata CE (original)', h))

    if os.path.exists('vit_focal_results.json'):
        r = load_result('vit_focal_results.json')
        experiments.append(('Focal Loss', r['history']))

    if os.path.exists('vit_ls_results.json'):
        r = load_result('vit_ls_results.json')
        experiments.append(('Label Smoothing', r['history']))

    if not experiments:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for name, h in experiments:
        epochs = range(1, len(h['val_acc']) + 1)
        ax1.plot(epochs, h['val_acc'], label=name)
        ax2.plot(epochs, h['val_loss'], label=name)

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Validation Accuracy')
    ax1.set_title('Validation Accuracy Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Loss')
    ax2.set_title('Validation Loss Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('ablation_curves.png', dpi=150)
    print("Saved ablation_curves.png")
    plt.close()


def plot_per_class_comparison():
    """Compare per-class F1 between best model and baseline."""
    if not (os.path.exists('vit_ls_results.json') and
            os.path.exists('best_baseline_cnn_eval.json')):
        return

    best = load_result('vit_ls_results.json')['final_report']
    baseline = load_result('best_baseline_cnn_eval.json')['report']

    # Get common species (skip summary keys)
    skip = {'accuracy', 'macro avg', 'weighted avg'}
    species = [k for k in best.keys() if k not in skip]

    improvements = []
    for sp in species:
        if sp in baseline:
            best_f1 = best[sp]['f1-score']
            base_f1 = baseline[sp]['f1-score']
            support = best[sp]['support']
            improvements.append((sp, best_f1 - base_f1, support, best_f1, base_f1))

    # Sort by improvement
    improvements.sort(key=lambda x: x[1])

    # Plot top 15 improved and top 15 degraded
    worst = improvements[:15]
    best_imp = improvements[-15:]
    selected = worst + best_imp

    fig, ax = plt.subplots(figsize=(12, 10))
    names = [f"{s[0]} (n={s[2]})" for s in selected]
    diffs = [s[1] for s in selected]
    colors = ['#f44336' if d < 0 else '#4CAF50' for d in diffs]

    ax.barh(range(len(names)), diffs, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('F1 Change (Label Smoothing vs EfficientNet-B3)')
    ax.set_title('Per-class F1 Change: Top 15 Improved & Degraded')
    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.savefig('per_class_comparison.png', dpi=150)
    print("Saved per_class_comparison.png")
    plt.close()


if __name__ == '__main__':
    rows = generate_table()

    if not rows:
        print("No result files found. Run experiments first.")
        exit(1)

    print_table(rows)
    save_table_csv(rows)
    plot_accuracy_comparison(rows)
    plot_training_curves()
    plot_per_class_comparison()

    print("\nDone! Generated:")
    print("  - ablation_table.csv")
    print("  - ablation_accuracy.png")
    print("  - ablation_curves.png")
    print("  - per_class_comparison.png")
