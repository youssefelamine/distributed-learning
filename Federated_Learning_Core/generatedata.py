import os
import json
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset
from collections import defaultdict

def generate_distributed_datasets(k: int, alpha: float, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)

    # Load FashionMNIST
    transform = transforms.ToTensor()
    full_dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    targets = np.array(full_dataset.targets)

    # Get class-wise indices
    class_indices = [np.where(targets == i)[0] for i in range(10)]

    # Dirichlet distribution to simulate non-iid split
    client_indices = [[] for _ in range(k)]
    for c in range(10):  # 10 classes
        np.random.seed(42)
        proportions = np.random.dirichlet(np.repeat(alpha, k))
        proportions = (np.cumsum(proportions) * len(class_indices[c])).astype(int)[:-1]
        split_indices = np.split(class_indices[c], proportions)
        for i in range(k):
            client_indices[i].extend(split_indices[i])

    # Save each client dataset
    for cid, indices in enumerate(client_indices):
        subset = Subset(full_dataset, indices)
        torch.save(subset, os.path.join(save_dir, f"client_{cid}.pt"))

    print(f"Saved {k} client datasets to {save_dir}")

def load_config(config_path: str):
    with open(config_path, "r") as f:
        return json.load(f)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Distributed Datasets")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)

    # Read alpha and num_clients from config
    alpha = config.get("alpha_dirichlet", 1.0)
    num_clients = config.get("num_clients", 10)
    data_dir = config.get("data_dir", "clients")

    generate_distributed_datasets(num_clients, alpha, data_dir)