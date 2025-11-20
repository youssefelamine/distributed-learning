import flwr as fl
import json
import torch
import sys
import os
import random
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from flwr.common import Parameters, ndarrays_to_parameters
from datetime import datetime

# Add current directory to path to import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import CustomFashionModel
from scaffoldclient_manager import ScaffoldClientManager
from scaffoldstrat import ScaffoldStrategy

def load_config(config_path: str = "config.json") -> dict:
    """Load configuration from JSON file"""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        print(f"✓ Configuration loaded from {config_path}")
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
        # Default to Net model
        raise ValueError(f"Unsupported dataset: {dataset_name}")

def get_initial_parameters(model: torch.nn.Module) -> Parameters:
    """Get initial model parameters"""
    parameters = [param.cpu().detach().numpy() for param in model.parameters()]
    return ndarrays_to_parameters(parameters)

def create_evaluate_fn(model: torch.nn.Module, config: dict):
    """Create evaluation function for server-side evaluation (optional)"""
    
    def evaluate(server_round: int, parameters: Parameters, config_dict: Dict[str, str]) -> Optional[Tuple[float, Dict[str, str]]]:
        """Evaluate global model (optional - implement if you have server-side test data)"""
        # This is optional - you can implement server-side evaluation here
        # if you have a global test dataset on the server
        return None
    
    return evaluate

def main():
    """Main server function"""
    
    # Load configuration
    config = load_config()
    
    print("🚀 Starting Scaffold Federated Learning Server")
    print("=" * 50)
    print(f"Strategy: Scaffold")
    print(f"Dataset: {config.get('dataset_name', 'Unknown')}")
    print(f"Number of rounds: {config['num_rounds']}")
    print(f"Number of clients: {config['num_clients']}")
    print(f"Min clients per round: {config['min_clients']}")
    print(f"Server address: {config['server_address']}")
    print("=" * 50)
    
    # Initialize model
    model = get_model_from_config(config)
    print(f"✓ Model initialized: {type(model).__name__}")
    
    # Get initial parameters
    initial_parameters = get_initial_parameters(model)
    print("✓ Initial parameters extracted")
    
    # Create evaluation function (optional)
    evaluate_fn = create_evaluate_fn(model, config)
    
    # Configure fit function - passes config parameters to clients
    def fit_config(server_round: int) -> Dict[str, str]:
        """Return training configuration for each round"""
        fit_config_dict = {
            "server_round": str(server_round),
            "epochs": str(config["epochs"]),
            "learning_rate": str(config["learning_rate"]),
            "batch_size": str(config["batch_size"]),
        }
        return fit_config_dict
    
    # Configure evaluate function - passes config parameters to clients
    def evaluate_config(server_round: int) -> Dict[str, str]:
        """Return evaluation configuration for each round"""
        eval_config_dict = {
            "server_round": str(server_round),
            "batch_size": str(config["batch_size"]),
        }
        return eval_config_dict
    
    # Create Scaffold strategy
    strategy = ScaffoldStrategy(
        fraction_fit=1.0,  # Use all available clients for training
        fraction_evaluate=1.0,  # Use all available clients for evaluation
        min_fit_clients=config["min_clients"],
        min_evaluate_clients=config["min_clients"],
        min_available_clients=config["min_clients"],
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=evaluate_config,
        accept_failures=True,
        initial_parameters=initial_parameters,
    )
    
    print("✓ Scaffold strategy configured")
    
    # Create results directory if it doesn't exist
    results_dir = Path(config.get("results_dir", "results"))
    results_dir.mkdir(exist_ok=True)
    print(f"✓ Results directory: {results_dir}")
    
    # Extract server address and port
    server_address = config["server_address"]
    if ":" in server_address:
        host, port = server_address.split(":")
        port = int(port)
    else:
        host = server_address
        port = 8080
    
    print(f"🌐 Starting server on {host}:{port}")
    print("Waiting for clients to connect...")
    print("Press Ctrl+C to stop the server")
    
    # Start server
    try:
        history = fl.server.start_server(
            server_address=f"{host}:{port}",
            config=fl.server.ServerConfig(num_rounds=config["num_rounds"]),
            strategy=strategy,
        )
        # Save results to file as a dict
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        results_path = results_dir / f"scaffold_{config.get('dataset_name', 'results')}_{timestamp}.json"
        history_dict = {
            "losses_distributed": getattr(history, "losses_distributed", []),
            "losses_centralized": getattr(history, "losses_centralized", []),
            "metrics_distributed_fit": getattr(history, "metrics_distributed_fit", []),
            "metrics_distributed": getattr(history, "metrics_distributed", []),
            "metrics_centralized": getattr(history, "metrics_centralized", []),
        }
        with open(results_path, "w") as f:
            import json
            json.dump(history_dict, f, indent=2)
        print(f"✓ Results saved to {results_path}")
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
    except Exception as e:
        print(f"✗ Server error: {e}")
        raise
    
    print("✓ Federated learning completed!")

if __name__ == "__main__":
    main()