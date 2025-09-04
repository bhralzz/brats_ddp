import os
import json
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import pathlib

class TrainingPlotter:
    def __init__(self, data_dir, output_dir):
        self.data_dir = pathlib.Path(data_dir)
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.folders = [f for f in self.data_dir.glob("*/train_reports") if f.is_dir()]
        self.data = {}

    def load_data(self):
        """Load record.json files from all folders."""
        print("Loading JSON data...")
        for folder in tqdm(self.folders, desc="Loading folders"):
            json_path = folder / "record.json"
            if json_path.exists():
                with open(json_path, 'r') as f:
                    self.data[folder.parent.name] = json.load(f)

    def plot_individual_metrics(self, epochs_limit=None):
        """Plot val_dice_mean, val_dice_tc, val_dice_wt, val_dice_et for each folder."""
        print("Plotting individual metrics...")
        for folder_name in tqdm(self.data, desc="Individual plots"):
            data = self.data[folder_name]
            epochs = data['epochs']
            if epochs_limit:
                epochs = epochs[:epochs_limit]
                val_dice_mean = data['val_dice_mean'][:epochs_limit]
                val_dice_tc = data['val_dice_tc'][:epochs_limit]
                val_dice_wt = data['val_dice_wt'][:epochs_limit]
                val_dice_et = data['val_dice_et'][:epochs_limit]
            else:
                val_dice_mean = data['val_dice_mean']
                val_dice_tc = data['val_dice_tc']
                val_dice_wt = data['val_dice_wt']
                val_dice_et = data['val_dice_et']

            plt.figure(figsize=(10, 6), facecolor='white')
            plt.plot(epochs, val_dice_mean, label='val_dice_mean', color='blue')
            plt.plot(epochs, val_dice_tc, label='val_dice_tc', color='green')
            plt.plot(epochs, val_dice_wt, label='val_dice_wt', color='red')
            plt.plot(epochs, val_dice_et, label='val_dice_et', color='purple')
            plt.xlabel('Epochs')
            plt.ylabel('Dice Score')
            plt.title(f'Dice Scores for {folder_name}')
            plt.legend()
            plt.grid(True)
            plt.gca().set_facecolor('white')
            suffix = f"_epochs_{epochs_limit}" if epochs_limit else ""
            plt.savefig(self.output_dir / f'{folder_name}_dice_scores{suffix}.png', dpi=300, bbox_inches='tight')
            plt.close()

    def plot_comparative_metrics(self, metric_key, filename, ylabel, epochs_limit=None):
        """Plot a specific metric for all folders in one figure."""
        print(f"Plotting comparative {metric_key}...")
        plt.figure(figsize=(10, 6), facecolor='white')
        for folder_name in tqdm(self.data, desc=f"Comparative {metric_key}"):
            data = self.data[folder_name]
            epochs = data['epochs']
            if epochs_limit:
                epochs = epochs[:epochs_limit]
                metric = data[metric_key][:epochs_limit]
            else:
                metric = data[metric_key]
            plt.plot(epochs, metric, label=folder_name)
        plt.xlabel('Epochs')
        plt.ylabel(ylabel)
        plt.title(f'Comparative {ylabel}')
        plt.legend()
        plt.grid(True)
        plt.gca().set_facecolor('white')
        suffix = f"_epochs_{epochs_limit}" if epochs_limit else ""
        plt.savefig(self.output_dir / f'{filename}{suffix}.png', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_comparative_barcharts(self):
        """Plot bar charts for best_dice and best_dice_epoch."""
        print("Plotting comparative bar charts...")
        folder_names = list(self.data.keys())
        best_dices = [self.data[fn]['best_dice'] for fn in folder_names]
        best_dice_epochs = [self.data[fn]['best_dice_epoch'] for fn in folder_names]

        # Plot best_dice
        plt.figure(figsize=(10, 6), facecolor='white')
        bars = plt.bar(folder_names, best_dices, color='skyblue', width=0.4)
        plt.axhline(y=max(best_dices), color='r', linestyle='--', label=f'Max Dice: {max(best_dices):.4f}')
        for bar, val in zip(bars, best_dices):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{val:.4f}',
                     ha='center', va='bottom')
        plt.xlabel('Model')
        plt.ylabel('Best Dice Score')
        plt.title('Best Dice Score Comparison')
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.grid(True, axis='y')
        plt.gca().set_facecolor('white')
        plt.savefig(self.output_dir / 'best_dice_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

        # Plot best_dice_epoch
        plt.figure(figsize=(10, 6), facecolor='white')
        bars = plt.bar(folder_names, best_dice_epochs, color='lightgreen', width=0.4)
        plt.axhline(y=min(best_dice_epochs), color='r', linestyle='--', label=f'Min Epoch: {min(best_dice_epochs)}')
        for bar, val in zip(bars, best_dice_epochs):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{val}',
                     ha='center', va='bottom')
        plt.xlabel('Model')
        plt.ylabel('Best Dice Epoch')
        plt.title('Best Dice Epoch Comparison')
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.grid(True, axis='y')
        plt.gca().set_facecolor('white')
        plt.savefig(self.output_dir / 'best_dice_epoch_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

    def generate_plots(self):
        """Generate all requested plots."""
        self.load_data()
        # Full epoch plots
        self.plot_individual_metrics()
        self.plot_comparative_metrics('val_dice_mean', 'mean_dice_compare', 'Validation Dice Mean')
        self.plot_comparative_metrics('val_dice_wt', 'wt_dice_compare', 'Validation Dice WT')
        self.plot_comparative_metrics('train_loss', 'loss_compare', 'Training Loss')
        # Initial 20 epochs
        self.plot_individual_metrics(epochs_limit=20)
        self.plot_comparative_metrics('val_dice_mean', 'mean_dice_compare', 'Validation Dice Mean', epochs_limit=20)
        self.plot_comparative_metrics('val_dice_wt', 'wt_dice_compare', 'Validation Dice WT', epochs_limit=20)
        self.plot_comparative_metrics('train_loss', 'loss_compare', 'Training Loss', epochs_limit=20)
        # Initial 50 epochs
        self.plot_individual_metrics(epochs_limit=50)
        self.plot_comparative_metrics('val_dice_mean', 'mean_dice_compare', 'Validation Dice Mean', epochs_limit=50)
        self.plot_comparative_metrics('val_dice_wt', 'wt_dice_compare', 'Validation Dice WT', epochs_limit=50)
        self.plot_comparative_metrics('train_loss', 'loss_compare', 'Training Loss', epochs_limit=50)
        # Bar charts
        self.plot_comparative_barcharts()

def main():
    data_dir = "../Data/wavelet_journey"
    output_dir = "../comparative_report/figs"
    plotter = TrainingPlotter(data_dir, output_dir)
    plotter.generate_plots()
    print("All plots generated successfully!")

if __name__ == "__main__":
    main()