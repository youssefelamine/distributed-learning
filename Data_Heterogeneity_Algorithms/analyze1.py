import json
import sys
import matplotlib.pyplot as plt

def plot_results(results_path):
    # Load data from results.json
    with open(results_path, 'r') as f:
        data = json.load(f)

    # Extract values
    accuracy_distributed = [entry.get('FL_accuracy', float('nan')) for entry in data['metrics_distributed_fit']]
    loss_distributed = data['losses_distributed']
    loss_centralized = data['losses_centralized']
    rounds = list(range(1, len(loss_distributed) + 1))

    # Plot 1: Accuracy (Distributed)
    plt.figure(figsize=(10, 5))
    plt.plot(rounds, accuracy_distributed, label='Accuracy (Distributed)', color='green')
    plt.xlabel('Rounds')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Over Rounds (Distributed Training)')
    plt.grid(True)
    plt.legend()
    plt.show()

    # Plot 2: Distributed Loss
    plt.figure(figsize=(10, 5))
    plt.plot(rounds, loss_distributed, label='Loss (Distributed)', color='blue')
    plt.xlabel('Rounds')
    plt.ylabel('Loss')
    plt.title('Distributed Loss Over Rounds')
    plt.grid(True)
    plt.legend()
    plt.show()

    # Plot 3: Centralized Loss
    plt.figure(figsize=(10, 5))
    plt.plot(rounds, loss_centralized, label='Loss (Centralized)', color='red')
    plt.xlabel('Rounds')
    plt.ylabel('Loss')
    plt.title('Centralized Loss Over Rounds')
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python plot_results.py path/to/results.json")
        sys.exit(1)

    results_json_path = sys.argv[1]
    plot_results(results_json_path)