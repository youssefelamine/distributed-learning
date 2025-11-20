import flwr as fl
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import json
import sys
import os
import argparse
import numpy as np
from pathlib import Path
import random
from flwr.client import start_client

# Add current directory to path to import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import CustomFashionModel
from scaffoldclient import ScaffoldClient
from generatedata import load_client_data  # or your data loader

# Set seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_config(config_path: str = "config.json") -> dict:
    """Load configuration from JSON file"""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        print(f"✗ Configuration file {config_path} not found!")
        raise
    except json.JSONDecodeError as e:
        print(f"✗ Error parsing configuration file: {e}")
        raise

def get_model_from_config(config: dict) -> torch.nn.Module:
    """Initialize model based on dataset in config"""
    dataset_name = config.get("dataset_name", "FashionMNIST")
    if dataset_name.lower() in ["fashionmnist", "fashion-mnist"]:
        return CustomFashionModel()
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

def load_dataset(config: dict, client_id: int):
    """Load and partition dataset for the client"""
    dataset_name = config.get("dataset_name", "FashionMNIST")
    batch_size = config.get("batch_size", 64)
    data_dir = config.get("data_dir", "./data")
    
    # Create data directory if it doesn't exist
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST/FashionMNIST normalization
    ])
    
    # Load dataset based on config
    if dataset_name.lower() in ["fashionmnist", "fashion-mnist"]:
        train_dataset = torchvision.datasets.FashionMNIST(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.FashionMNIST(
            root=data_dir, train=False, download=True, transform=transform
        )
    else:
        # Default to MNIST
        train_dataset = torchvision.datasets.MNIST(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = torchvision.datasets.MNIST(
            root=data_dir, train=False, download=True, transform=transform
        )
    
    # Partition dataset among clients
    num_clients = config.get("num_clients", 10)
    
    # Simple IID partitioning (you can modify this for non-IID scenarios)
    train_size = len(train_dataset)
    test_size = len(test_dataset)
    
    # Calculate indices for this client
    train_indices_per_client = train_size // num_clients
    test_indices_per_client = test_size // num_clients
    
    train_start_idx = client_id * train_indices_per_client
    train_end_idx = (client_id + 1) * train_indices_per_client if client_id < num_clients - 1 else train_size
    
    test_start_idx = client_id * test_indices_per_client
    test_end_idx = (client_id + 1) * test_indices_per_client if client_id < num_clients - 1 else test_size
    
    # Create subsets for this client
    train_indices = list(range(train_start_idx, train_end_idx))
    test_indices = list(range(test_start_idx, test_end_idx))
    
    client_train_dataset = Subset(train_dataset, train_indices)
    client_test_dataset = Subset(test_dataset, test_indices)
    
    # Create data loaders
    train_loader = DataLoader(
        client_train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0
    )
    test_loader = DataLoader(
        client_test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=0
    )
    
    print(f"✓ Client {client_id} dataset loaded:")
    print(f"  - Training samples: {len(client_train_dataset)}")
    print(f"  - Test samples: {len(client_test_dataset)}")
    
    return train_loader, test_loader

def load_non_iid_dataset(config: dict, client_id: int):
    """Load non-IID dataset using Dirichlet distribution (advanced partitioning)"""
    # This is a more sophisticated partitioning method
    # You can implement this if you need non-IID data distribution
    
    dataset_name = config.get("dataset_name", "FashionMNIST")
    batch_size = config.get("batch_size", 64)
    data_dir = config.get("data_dir", "./data")
    alpha = config.get("alpha_dirichlet", 0.1)
    
    # For now, fall back to simple partitioning
    # You can implement Dirichlet-based partitioning here
    return load_dataset(config, client_id)

def main():
    """Main client function"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Scaffold Federated Learning Client")
    parser.add_argument("--client-id", type=int, required=True, help="Client ID (0-based)")
    parser.add_argument("--config", type=str, default="config.json", help="Config file path")
    args = parser.parse_args()
    
    client_id = args.client_id
    config_path = args.config
    
    # Load configuration
    config = load_config(config_path)
    
    print("🚀 Starting Scaffold Federated Learning Client")
    print("=" * 50)
    print(f"Client ID: {client_id}")
    print(f"Strategy: Scaffold")
    print(f"Dataset: {config.get('dataset_name', 'Unknown')}")
    print(f"Server address: {config['server_address']}")
    print("=" * 50)
    
    # Check device availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✓ Using device: {device}")
    
    # Initialize model
    model = get_model_from_config(config)
    print(f"✓ Model initialized: {type(model).__name__}")
    
    # Load dataset for this client
    train_loader, test_loader = load_dataset(config, client_id)
    
    # Create Scaffold client
    client = ScaffoldClient(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        config=config
    )
    
    print("✓ Scaffold client created")
    
    # Extract server address
    server_address = config["server_address"]
    print(f"🌐 Connecting to server at {server_address}")
    
    try:
        # Start client
        fl.client.start_numpy_client(
            server_address=server_address,
            client=client
        )
        print("✓ Client training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n🛑 Client stopped by user")
    except Exception as e:
        print(f"✗ Client error: {e}")
        raise

if __name__ == "__main__":
    main()