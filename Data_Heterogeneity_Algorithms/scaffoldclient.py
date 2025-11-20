import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import OrderedDict
import copy

class ScaffoldClient(fl.client.NumPyClient):
    def __init__(self, model, train_loader, test_loader, device, config):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config
        
        # Scaffold-specific control variates
        self.client_control = None  # Client control variate (c_i)
        self.server_control = None  # Server control variate (c)
        
        # Initialize control variates
        self._init_control_variates()
        
        # Criterion
        self.criterion = nn.CrossEntropyLoss()
        
    def _init_control_variates(self):
        """Initialize client and server control variates to zero"""
        self.client_control = [torch.zeros_like(param) for param in self.model.parameters()]
        self.server_control = [torch.zeros_like(param) for param in self.model.parameters()]
    
    def _parameters_to_tensors(self, parameters: List[np.ndarray]) -> List[torch.Tensor]:
        """Convert numpy parameters to torch tensors"""
        return [torch.tensor(param, dtype=torch.float32, device=self.device) for param in parameters]
    
    def _tensors_to_parameters(self, tensors: List[torch.Tensor]) -> List[np.ndarray]:
        """Convert torch tensors to numpy parameters"""
        return [tensor.cpu().detach().numpy() for tensor in tensors]
    
    def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
        """Return current model parameters"""
        return [param.cpu().detach().numpy() for param in self.model.parameters()]
    
    def set_parameters(self, parameters: List[np.ndarray]):
        """Set model parameters"""
        params_dict = zip(self.model.parameters(), parameters)
        for param, new_param in params_dict:
            param.data = torch.tensor(new_param, dtype=param.dtype, device=param.device)
    
    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        """Train the model using Scaffold algorithm"""
        # Set received global model parameters
        self.set_parameters(parameters)
        # Extract server control variate from config if available
        if "server_control" in config:
            server_control_params = config["server_control"]
            self.server_control = self._parameters_to_tensors(server_control_params)
        # Store initial model parameters
        initial_params = [param.clone() for param in self.model.parameters()]
        # Perform local training with Scaffold correction
        num_examples, train_loss, train_correct = self._train_scaffold_with_metrics()
        train_accuracy = train_correct / num_examples if num_examples > 0 else 0.0
        # Calculate parameter difference (Δx)
        param_diff = []
        for initial, current in zip(initial_params, self.model.parameters()):
            param_diff.append(current - initial)
        # Update client control variate
        self._update_client_control(param_diff)
        # Return updated parameters, number of examples, and metrics (loss, accuracy)
        updated_params = self.get_parameters({})
        client_control_params = self._tensors_to_parameters(self.client_control)
        return updated_params, num_examples, {
            "loss": float(train_loss),
            "accuracy": float(train_accuracy),
            # Optionally, keep these for server-side SCAFFOLD logic:
            # "client_control": json.dumps([arr.tolist() for arr in client_control_params]),
            # "param_diff": json.dumps([arr.tolist() for arr in self._tensors_to_parameters(param_diff)])
        }
    
    def _train_scaffold_with_metrics(self) -> Tuple[int, float, int]:
        """Train and return (num_examples, total_loss, correct) for metrics."""
        self.model.train()
        optimizer = optim.SGD(self.model.parameters(), lr=self.config["learning_rate"])
        num_examples = 0
        total_loss = 0.0
        correct = 0
        epochs = self.config.get("epochs", 1)
        max_grad_norm = self.config.get("max_grad_norm", None)
        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                # Gradient clipping
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                self._apply_scaffold_correction(optimizer)
                optimizer.step()
                num_examples += len(data)
                total_loss += loss.item() * len(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
        avg_loss = total_loss / num_examples if num_examples > 0 else 0.0
        return num_examples, avg_loss, correct
    
    def _apply_scaffold_correction(self, optimizer):
        """Apply Scaffold control variate correction to gradients"""
        with torch.no_grad():
            for param, c_i, c in zip(self.model.parameters(), self.client_control, self.server_control):
                if param.grad is not None:
                    # Apply control variate correction: g = g - c_i + c
                    param.grad += c - c_i
    
    def _update_client_control(self, param_diff: List[torch.Tensor]):
        """Update client control variate based on parameter difference"""
        K = self.config.get("epochs", 1) * len(self.train_loader)  # Total local steps
        lr = self.config["learning_rate"]
        
        with torch.no_grad():
            for i, (delta_x, c_i, c) in enumerate(zip(param_diff, self.client_control, self.server_control)):
                # Update client control: c_i^{new} = c_i - c + (1/(K*lr)) * Δx
                self.client_control[i] = c_i - c + (1.0 / (K * lr)) * delta_x
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[float, int, Dict]:
        """Evaluate the model"""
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
                total_loss += loss.item()
                
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += len(target)
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / len(self.test_loader) if len(self.test_loader) > 0 else 0.0
        
        return avg_loss, total, {"accuracy": accuracy}