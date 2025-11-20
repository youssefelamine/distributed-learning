import os
import json
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset, DataLoader
from collections import defaultdict


def generate_distributed_datasets(k: int, alpha: float, save_dir: str) -> None:
    """Generate non-IID distributed datasets for federated learning"""
    os.makedirs(save_dir, exist_ok=True)

    # Load FashionMNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))  # FashionMNIST normalization
    ])
    
    full_train_dataset = datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transform
    )
    full_test_dataset = datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=transform
    )
    
    train_targets = np.array(full_train_dataset.targets)
    test_targets = np.array(full_test_dataset.targets)

    # Get class-wise indices for training data
    train_class_indices = [np.where(train_targets == i)[0] for i in range(10)]
    test_class_indices = [np.where(test_targets == i)[0] for i in range(10)]

    # Dirichlet distribution to simulate non-iid split
    np.random.seed(42)
    client_train_indices = [[] for _ in range(k)]
    client_test_indices = [[] for _ in range(k)]
    
    # Distribute training data
    for c in range(10):  # 10 classes
        proportions = np.random.dirichlet(np.repeat(alpha, k))
        proportions = (np.cumsum(proportions) * len(train_class_indices[c])).astype(int)[:-1]
        split_indices = np.split(train_class_indices[c], proportions)
        for i in range(k):
            if len(split_indices[i]) > 0:
                client_train_indices[i].extend(split_indices[i])

    # Distribute test data (same distribution as training)
    for c in range(10):  # 10 classes
        proportions = np.random.dirichlet(np.repeat(alpha, k))
        proportions = (np.cumsum(proportions) * len(test_class_indices[c])).astype(int)[:-1]
        split_indices = np.split(test_class_indices[c], proportions)
        for i in range(k):
            if len(split_indices[i]) > 0:
                client_test_indices[i].extend(split_indices[i])

    # Save each client dataset
    for cid in range(k):
        train_subset = Subset(full_train_dataset, client_train_indices[cid])
        test_subset = Subset(full_test_dataset, client_test_indices[cid])
        
        client_data = {
            'train_dataset': train_subset,
            'test_dataset': test_subset,
            'train_size': len(client_train_indices[cid]),
            'test_size': len(client_test_indices[cid])
        }
        
        torch.save(client_data, os.path.join(save_dir, f"client_{cid}.pt"))
        print(f"Client {cid}: Train samples: {len(client_train_indices[cid])}, Test samples: {len(client_test_indices[cid])}")

    print(f"✅ Saved {k} client datasets to {save_dir}")


def load_client_data(client_id: int, data_dir: str = "clients", batch_size: int = 64):
    """Load data for a specific client"""
    client_file = os.path.join(data_dir, f"client_{client_id}.pt")
    
    if not os.path.exists(client_file):
        raise FileNotFoundError(f"Client data file not found: {client_file}")
    
    client_data = torch.load(client_file)
    
    train_loader = DataLoader(
        client_data['train_dataset'], 
        batch_size=batch_size, 
        shuffle=True,
        drop_last=False
    )
    
    test_loader = DataLoader(
        client_data['test_dataset'], 
        batch_size=batch_size, 
        shuffle=False,
        drop_last=False
    )
    
    return train_loader, test_loader


def load_config(config_path: str):
    """Load configuration from JSON file"""
    with open(config_path, "r") as f:
        return json.load(f)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Distributed Datasets")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)

    # Read parameters from config
    alpha = config.get("alpha_dirichlet", 1.0)
    num_clients = config.get("num_clients", 10)
    data_dir = config.get("data_dir", "clients")

    print(f"🚀 Generating datasets with {num_clients} clients, alpha={alpha}")
    generate_distributed_datasets(num_clients, alpha, data_dir)