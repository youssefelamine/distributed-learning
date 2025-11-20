"""
Custom CNN model for Fashion-MNIST classification.

This module defines a convolutional neural network architecture
optimized for Fashion-MNIST dataset classification tasks in 
federated learning scenarios.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np


class CustomFashionModel(nn.Module):

    def __init__(self):
        """Initialize the CustomFashionModel architecture."""
        super(CustomFashionModel, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels=1, 
            out_channels=32, 
            kernel_size=3, 
            stride=1, 
            padding=1
        )
        self.conv2 = nn.Conv2d(
            in_channels=32, 
            out_channels=64, 
            kernel_size=3, 
            stride=1, 
            padding=1
        )
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        """
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def train_epoch(
        self, 
        train_loader: torch.utils.data.DataLoader, 
        criterion: nn.Module, 
        optimizer: torch.optim.Optimizer, 
        device: torch.device
    ) -> Tuple[float, float]:

        self.train()
        total_loss = 0.0
        correct = 0
        
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = self(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_loss += loss.item()
            correct += (output.argmax(dim=1) == target).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = correct / len(train_loader.dataset)
        return avg_loss, accuracy

    def test_epoch(
        self, 
        test_loader: torch.utils.data.DataLoader, 
        criterion: nn.Module, 
        device: torch.device
    ) -> Tuple[float, float]:
        """
        Evaluate the model on test data.
        """
        self.eval()
        total_loss = 0.0
        correct = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = self(data)
                loss = criterion(output, target)
                total_loss += loss.item()
                correct += (output.argmax(dim=1) == target).sum().item()
        
        avg_loss = total_loss / len(test_loader)
        accuracy = correct / len(test_loader.dataset)
        return avg_loss, accuracy

    def get_model_parameters(self) -> List[np.ndarray]:

        return [param.cpu().detach().numpy() for param in self.parameters()]

    def set_model_parameters(self, parameters: List[np.ndarray]) -> None:

        for param, new_param in zip(self.parameters(), parameters):
            param.data = torch.tensor(new_param).to(param.device)
