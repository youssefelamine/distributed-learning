import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import json
from typing import Dict, Tuple, List
from model import CustomFashionModel
import os


class FlowerTorchClient(fl.client.NumPyClient):
    def __init__(self, client_id: str):
        self.client_id = client_id

        # Load config
        with open("config.json", "r") as f:
            config = json.load(f)
        self.total_clients = config.get("total_clients", 1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load partitioned data (already saved as torch Subset)
        self.train_data = torch.load(f"clients/client_{client_id}.pt")
        self.test_data = torch.load(f"clients/test.pt") if os.path.exists("clients/test.pt") else None

        self.train_loader = DataLoader(self.train_data, batch_size=32, shuffle=True)
        self.test_loader = DataLoader(self.test_data, batch_size=128, shuffle=False) if self.test_data else None

        # Create model
        self.model = CustomFashionModel().to(self.device)
        print(f"🌸 PyTorch Client {client_id} initialized")

    def get_parameters(self, config: Dict = {}) -> List[np.ndarray]:
        return self.model.get_model_parameters()

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        self.model.set_model_parameters(parameters)

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)
        epochs = int(config.get("epochs", 1))
        lr = float(config.get("lr", 0.01))
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for _ in range(epochs):
            train_loss, train_acc = self.model.train_epoch(self.train_loader, criterion, optimizer, self.device)

        return self.model.get_model_parameters(), len(self.train_loader.dataset), {"loss": train_loss, "accuracy": train_acc}

    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        criterion = nn.CrossEntropyLoss()
        if self.test_loader is None:
            return 0.0, 0, {}
        test_loss, test_acc = self.model.test_epoch(self.test_loader, criterion, self.device)
        return float(test_loss), len(self.test_loader.dataset), {"loss": float(test_loss), "accuracy": float(test_acc)}


def create_client(client_id: str):
    return FlowerTorchClient(client_id)