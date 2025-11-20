import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
from typing import Dict, List, Tuple
from model import CustomFashionModel
from torch.utils.data import DataLoader


class FedProxClient(fl.client.NumPyClient):
    def __init__(self, train_loader, test_loader, device, config, mu=0.1):
        self.model = CustomFashionModel().to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config
        self.mu = mu
        self.criterion = nn.CrossEntropyLoss()

    def get_parameters(self, config: Dict[str, str] = {}):
        return [param.cpu().detach().numpy() for param in self.model.parameters()]

    def set_parameters(self, parameters: List[np.ndarray]):
        params_dict = zip(self.model.parameters(), parameters)
        for param, new_param in params_dict:
            param.data = torch.tensor(new_param, dtype=param.dtype, device=param.device)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, str] = {}):
        self.set_parameters(parameters)
        optimizer = optim.SGD(self.model.parameters(), lr=self.config.get("learning_rate", 0.01))
        epochs = self.config.get("epochs", 1)
        max_grad_norm = self.config.get("max_grad_norm", None)
        mu = config.get("prox_mu", self.mu)
        self.model.train()
        num_examples = 0
        total_loss = 0.0
        correct = 0
        initial_params = [param.clone().detach() for param in self.model.parameters()]
        for epoch in range(epochs):
            for data, target in self.train_loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                # Add FedProx proximal term
                prox_reg = 0.0
                for w, w0 in zip(self.model.parameters(), initial_params):
                    prox_reg += ((w - w0).norm(2) ** 2)
                loss = loss + (mu / 2.0) * prox_reg
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                optimizer.step()
                num_examples += len(data)
                total_loss += loss.item() * len(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
        avg_loss = total_loss / num_examples if num_examples > 0 else 0.0
        accuracy = correct / num_examples if num_examples > 0 else 0.0
        return self.get_parameters(), num_examples, {"loss": float(avg_loss), "accuracy": float(accuracy)}

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str] = {}):
        self.set_parameters(parameters)
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                total_loss += loss.item() * len(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += len(data)
        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        return avg_loss, total, {"accuracy": accuracy}


def load_data(client_id, total_clients, batch_size=32):
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_dataset = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)
    data_per_client = len(train_dataset) // total_clients
    start = client_id * data_per_client
    end = start + data_per_client if client_id < total_clients - 1 else len(train_dataset)
    indices = list(range(start, end))
    train_subset = torch.utils.data.Subset(train_dataset, indices)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def main():
    import sys
    with open("config.json", "r") as f:
        config = json.load(f)
    client_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    total_clients = config.get("total_clients", 1)
    batch_size = config.get("batch_size", 32)
    mu = config.get("fedprox", {}).get("mu", 0.01)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = load_data(client_id, total_clients, batch_size)
    client = FedProxClient(train_loader, test_loader, device, config, mu)
    fl.client.start_numpy_client(server_address=config.get("server_address", "localhost:8080"), client=client)


if __name__ == "__main__":
    main()