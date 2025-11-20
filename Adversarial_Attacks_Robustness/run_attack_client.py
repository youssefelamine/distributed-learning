import sys
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from model import CustomFashionModel
from client_attack import AttackClient
import flwr as fl

def get_client_id():
    # Get client id from command line or default to 0
    return int(sys.argv[2]) if len(sys.argv) > 2 else 0

def get_attack_type():
    # Get attack type from command line or default to "none"
    return sys.argv[1] if len(sys.argv) > 1 else "none"

def prepare_data(batch_size=64, alpha=1.0, num_clients=10, seed=42):
    # Download and transform FashionMNIST
    transform = transforms.ToTensor()
    train_data = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_data = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)

    # Dirichlet split for non-IID
    np.random.seed(seed)
    labels = np.array(train_data.targets)
    idxs = np.arange(len(labels))
    client_indices = [[] for _ in range(num_clients)]
    for cls in range(10):
        idx_cls = idxs[labels == cls]
        proportions = np.random.dirichlet([alpha] * num_clients)
        splits = np.split(idx_cls, (np.cumsum(proportions)[:-1] * len(idx_cls)).astype(int))
        for cid, idx in enumerate(splits):
            client_indices[cid].extend(idx)
    for cid in range(num_clients):
        np.random.shuffle(client_indices[cid])

    cid = get_client_id()
    train_subset = Subset(train_data, client_indices[cid])
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def launch_client():
    batch_size = 64
    alpha = 1.0
    num_clients = 10
    seed = 42

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomFashionModel().to(device)
    train_loader, test_loader = prepare_data(batch_size, alpha, num_clients, seed)
    attack_type = get_attack_type()

    client = AttackClient(model, train_loader, test_loader, device, attack_type=attack_type)
    fl.client.start_client(server_address="localhost:8081", client=client.to_client())

if __name__ == "__main__":
    launch_client()