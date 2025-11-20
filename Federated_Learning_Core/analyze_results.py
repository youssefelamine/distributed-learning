import json
import os
import argparse
from typing import Optional, Dict
import matplotlib.pyplot as plt
from prettytable import PrettyTable


class ResultsVisualizer:
    def __init__(self) -> None:
        self.results1: Optional[Dict] = None
        self.results2: Optional[Dict] = None
        self.label1 = "File 1"
        self.label2 = "File 2"

    def load_simulation_results(self, file_name1: str, file_name2: str) -> None:
        with open(file_name1, "r") as f1, open(file_name2, "r") as f2:
            self.results1 = json.load(f1)
            self.results2 = json.load(f2)
        print(f"✅ Loaded results from {file_name1} and {file_name2}")

    def plot_comparison(self, fig_directory: str, title_prefix: str = "") -> None:
        if self.results1 is None or self.results2 is None:
            print("⚠️ Results not loaded for both files.")
            return

        os.makedirs(fig_directory, exist_ok=True)

        # Helper to plot a comparison line plot
        def plot_two_lines(data1, data2, ylabel, filename, title_suffix):
            plt.figure()
            rounds1 = range(1, len(data1) + 1)
            rounds2 = range(1, len(data2) + 1)

            plt.plot(rounds1, data1, marker='o', label=self.label1)
            plt.plot(rounds2, data2, marker='x', label=self.label2)

            plt.title(f"{title_prefix} {title_suffix}".strip())
            plt.xlabel("Round")
            plt.ylabel(ylabel)
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            save_path = os.path.join(fig_directory, filename)
            plt.savefig(save_path)
            plt.close()
            print(f"📈 Saved plot: {save_path}")

        # Plot distributed losses comparison
        dist_losses1 = self.results1.get("losses_distributed", [])
        dist_losses2 = self.results2.get("losses_distributed", [])
        if dist_losses1 and dist_losses2:
            plot_two_lines(dist_losses1, dist_losses2, "Loss", f"comparison_losses_distributed_{title_prefix}.png", "Loss over Rounds (Distributed)")

        # Plot centralized losses comparison
        cent_losses1 = self.results1.get("losses_centralized", [])
        cent_losses2 = self.results2.get("losses_centralized", [])
        if cent_losses1 and cent_losses2:
            plot_two_lines(cent_losses1, cent_losses2, "Loss", f"comparison_losses_centralized_{title_prefix}.png", "Loss over Rounds (Centralized)")

        # Plot accuracy comparison (distributed fit)
        def extract_accuracies(results):
            if "metrics_distributed_fit" in results:
                return [m.get("accuracy", 0) for m in results["metrics_distributed_fit"]]
            return []

        acc1 = extract_accuracies(self.results1)
        acc2 = extract_accuracies(self.results2)
        if acc1 and acc2:
            plot_two_lines(acc1, acc2, "Accuracy", f"comparison_accuracy_distributed_fit_{title_prefix}.png", "Accuracy over Rounds (Distributed Fit)")

    def print_comparison_table(self) -> None:
        if self.results1 is None or self.results2 is None:
            print("⚠️ Results not loaded for both files.")
            return

        rounds = max(
            len(self.results1.get("losses_distributed", [])),
            len(self.results1.get("losses_centralized", [])),
            len(self.results1.get("metrics_distributed_fit", [])),
            len(self.results2.get("losses_distributed", [])),
            len(self.results2.get("losses_centralized", [])),
            len(self.results2.get("metrics_distributed_fit", [])),
        )

        table = PrettyTable()
        table.field_names = [
            "Round",
            f"Loss (Distributed) {self.label1}",
            f"Loss (Centralized) {self.label1}",
            f"Accuracy (Distributed) {self.label1}",
            f"Loss (Distributed) {self.label2}",
            f"Loss (Centralized) {self.label2}",
            f"Accuracy (Distributed) {self.label2}",
        ]

        for i in range(rounds):
            ld1 = self.results1.get("losses_distributed", [])
            lc1 = self.results1.get("losses_centralized", [])
            md1 = self.results1.get("metrics_distributed_fit", [])

            ld2 = self.results2.get("losses_distributed", [])
            lc2 = self.results2.get("losses_centralized", [])
            md2 = self.results2.get("metrics_distributed_fit", [])

            row = [
                i + 1,
                round_val(ld1[i]) if i < len(ld1) else "N/A",
                round_val(lc1[i]) if i < len(lc1) else "N/A",
                round_val(md1[i]["accuracy"]) if i < len(md1) else "N/A",
                round_val(ld2[i]) if i < len(ld2) else "N/A",
                round_val(lc2[i]) if i < len(lc2) else "N/A",
                round_val(md2[i]["accuracy"]) if i < len(md2) else "N/A",
            ]
            table.add_row(row)

        print(table)


def round_val(val):
    if isinstance(val, float):
        return f"{val:.4f}"
    return val


def main():
    parser = argparse.ArgumentParser(description="Compare two federated learning results JSON files.")
    parser.add_argument("results_file1", help="Path to the first results JSON file")
    parser.add_argument("results_file2", help="Path to the second results JSON file")
    parser.add_argument("--fig_dir", default="figures", help="Directory to save comparison plots")
    parser.add_argument("--title", default="", help="Title prefix for plots")
    args = parser.parse_args()

    visualizer = ResultsVisualizer()
    visualizer.label1 = os.path.basename(args.results_file1)
    visualizer.label2 = os.path.basename(args.results_file2)
    visualizer.load_simulation_results(args.results_file1, args.results_file2)
    visualizer.print_comparison_table()
    visualizer.plot_comparison(args.fig_dir, args.title)


if __name__ == "__main__":
    main()