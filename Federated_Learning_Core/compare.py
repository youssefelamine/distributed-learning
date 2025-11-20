import json
import os
import argparse
import matplotlib.pyplot as plt
from datetime import datetime

def load_results(filename):
    with open(filename, "r") as f:
        return json.load(f)

def plot_comparison(file1_data, file2_data, fig_dir, title, label1, label2):
    os.makedirs(fig_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # Distributed Loss
    rounds1 = len(file1_data.get("losses_distributed", []))
    rounds2 = len(file2_data.get("losses_distributed", []))
    rounds = max(rounds1, rounds2)

    plt.figure(figsize=(8,5))
    plt.plot(range(1, rounds1 + 1), file1_data.get("losses_distributed", []), 'o-', label=f"{label1} Distributed Loss")
    plt.plot(range(1, rounds2 + 1), file2_data.get("losses_distributed", []), 's-', label=f"{label2} Distributed Loss")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.title(f"{title} - Distributed Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"distributed_loss_comparison_{title.replace(' ', '_')}_{timestamp}.png"))
    plt.close()

    # Centralized Loss
    rounds1 = len(file1_data.get("losses_centralized", []))
    rounds2 = len(file2_data.get("losses_centralized", []))

    plt.figure(figsize=(8,5))
    plt.plot(range(1, rounds1 + 1), file1_data.get("losses_centralized", []), 'o-', label=f"{label1} Centralized Loss")
    plt.plot(range(1, rounds2 + 1), file2_data.get("losses_centralized", []), 's-', label=f"{label2} Centralized Loss")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.title(f"{title} - Centralized Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"centralized_loss_comparison_{title.replace(' ', '_')}_{timestamp}.png"))
    plt.close()

    # Accuracy (Distributed Fit)
    acc1 = [m.get("accuracy", 0) for m in file1_data.get("metrics_distributed_fit", [])]
    acc2 = [m.get("accuracy", 0) for m in file2_data.get("metrics_distributed_fit", [])]

    plt.figure(figsize=(8,5))
    plt.plot(range(1, len(acc1) + 1), acc1, 'o-', label=f"{label1} Accuracy")
    plt.plot(range(1, len(acc2) + 1), acc2, 's-', label=f"{label2} Accuracy")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.title(f"{title} - Accuracy (Distributed Fit)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"accuracy_comparison_{title.replace(' ', '_')}_{timestamp}.png"))
    plt.close()

    print(f"✅ Plots saved in folder: {fig_dir}")

def main():
    parser = argparse.ArgumentParser(description="Compare two federated learning results JSON files")
    parser.add_argument("file1", help="First results JSON file")
    parser.add_argument("file2", help="Second results JSON file")
    parser.add_argument("--fig_dir", default="figures", help="Directory to save plots")
    parser.add_argument("--title", default="Comparison", help="Title prefix for plots")
    args = parser.parse_args()

    data1 = load_results(args.file1)
    data2 = load_results(args.file2)

    label1 = os.path.splitext(os.path.basename(args.file1))[0]
    label2 = os.path.splitext(os.path.basename(args.file2))[0]

    plot_comparison(data1, data2, args.fig_dir, args.title, label1, label2)

if __name__ == "__main__":
    main()