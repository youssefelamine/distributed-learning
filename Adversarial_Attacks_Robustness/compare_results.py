import json
import sys
import os
import matplotlib.pyplot as plt

def load_metrics(filepath):
    with open(filepath, "r") as f:
        data = json.load(f)
    # Try both possible locations for metrics
    acc = None
    loss = None
    if "FL_accuracy" in data:
        acc = data["FL_accuracy"]
    elif "metrics_distributed" in data and "FL_accuracy" in data["metrics_distributed"]:
        acc = data["metrics_distributed"]["FL_accuracy"]
    if "FL_loss" in data:
        loss = data["FL_loss"]
    elif "metrics_distributed" in data and "FL_loss" in data["metrics_distributed"]:
        loss = data["metrics_distributed"]["FL_loss"]
    # Convert to lists of (round, value) if dict
    if isinstance(acc, dict):
        acc = sorted([(int(k), v) for k, v in acc.items()])
    if isinstance(loss, dict):
        loss = sorted([(int(k), v) for k, v in loss.items()])
    return acc, loss

def plot_and_save(files, labels, outdir="figures"):
    os.makedirs(outdir, exist_ok=True)

    # Plot Accuracy
    plt.figure()
    for f, label in zip(files, labels):
        acc, _ = load_metrics(f)
        if acc:
            rounds, values = zip(*acc)
            plt.plot(rounds, values, label=label)
    plt.title("FL_accuracy")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "accuracy_comparison.png"))
    plt.close()

    # Plot Loss
    plt.figure()
    for f, label in zip(files, labels):
        _, loss = load_metrics(f)
        if loss:
            rounds, values = zip(*loss)
            plt.plot(rounds, values, label=label)
    plt.title("FL_loss")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "loss_comparison.png"))
    plt.close()

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python compare_results.py file1.json file2.json file3.json")
        sys.exit(1)
    files = sys.argv[1:]
    labels = [os.path.splitext(os.path.basename(f))[0] for f in files]
    plot_and_save(files, labels)