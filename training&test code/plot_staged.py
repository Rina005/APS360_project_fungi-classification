"""
Plot training curves for staged fine-tuning experiments.
Reads *_results.json files and generates comparison plots.
"""

import json
import sys
import matplotlib.pyplot as plt
import numpy as np


def plot_single_experiment(results_file, output_file=None):
    """Plot stage 1 + stage 2 training curves for one experiment."""
    with open(results_file, 'r') as f:
        results = json.load(f)

    s1 = results['stage1_history']
    s2 = results['stage2_history']
    config = results['config']

    s1_epochs = list(range(1, len(s1['train_loss']) + 1))
    s2_epochs = list(range(len(s1_epochs) + 1,
                           len(s1_epochs) + len(s2['train_loss']) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    title = f"loss={config['loss']}"
    if config['loss'] == 'focal':
        title += f", gamma={config['gamma']}"
    if config.get('mixup'):
        title += f", mixup(alpha={config['mixup_alpha']})"

    # Loss
    ax = axes[0]
    ax.plot(s1_epochs, s1['train_loss'], 'b-', label='Train (S1)')
    ax.plot(s1_epochs, s1['val_loss'], 'r-', label='Val (S1)')
    ax.plot(s2_epochs, s2['train_loss'], 'b--', label='Train (S2)')
    ax.plot(s2_epochs, s2['val_loss'], 'r--', label='Val (S2)')
    ax.axvline(x=s1_epochs[-1] + 0.5, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'Loss — {title}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[1]
    ax.plot(s1_epochs, s1['train_acc'], 'b-', label='Train (S1)')
    ax.plot(s1_epochs, s1['val_acc'], 'r-', label='Val (S1)')
    ax.plot(s2_epochs, s2['train_acc'], 'b--', label='Train (S2)')
    ax.plot(s2_epochs, s2['val_acc'], 'r--', label='Val (S2)')
    ax.axvline(x=s1_epochs[-1] + 0.5, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'Accuracy — {title}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ROC-AUC
    ax = axes[2]
    ax.plot(s1_epochs, s1['roc_auc'], 'g-', label='Stage 1')
    ax.plot(s2_epochs, s2['roc_auc'], 'g--', label='Stage 2')
    ax.axvline(x=s1_epochs[-1] + 0.5, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Macro ROC-AUC')
    ax.set_title(f'ROC-AUC — {title}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_file is None:
        output_file = results_file.replace('_results.json', '_curves.png')
    plt.savefig(output_file, dpi=150)
    print(f"Saved to {output_file}")
    plt.show()


def plot_ablation_comparison(result_files, labels, output_file='ablation_curves.png'):
    """Compare val accuracy curves across multiple experiments."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for rfile, label in zip(result_files, labels):
        with open(rfile, 'r') as f:
            results = json.load(f)

        s1 = results['stage1_history']
        s2 = results['stage2_history']

        all_val_acc = s1['val_acc'] + s2['val_acc']
        all_val_loss = s1['val_loss'] + s2['val_loss']
        epochs = list(range(1, len(all_val_acc) + 1))

        ax1.plot(epochs, all_val_acc, label=label)
        ax2.plot(epochs, all_val_loss, label=label)

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Val Accuracy')
    ax1.set_title('Ablation: Validation Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Val Loss')
    ax2.set_title('Ablation: Validation Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    print(f"Saved to {output_file}")
    plt.show()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python plot_staged.py <results.json>          # single experiment")
        print("  python plot_staged.py f1.json f2.json ...     # ablation comparison")
        sys.exit(1)

    if len(sys.argv) == 2:
        plot_single_experiment(sys.argv[1])
    else:
        files = sys.argv[1:]
        # Derive labels from filenames
        labels = [f.replace('_results.json', '') for f in files]
        plot_ablation_comparison(files, labels)
