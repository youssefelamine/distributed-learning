"""
Federated Learning Server for FedAvg and FedProx strategies.

This module implements a Flower FL server that supports multiple
federated learning strategies including FedAvg and FedProx.
"""

import flwr as fl
import numpy as np
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from flwr.common import Parameters, FitRes, EvaluateRes, Scalar
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy

# Import strategies
from strategies import CustomFedAvg, FedProxStrategy

# Map algorithm name to strategy class
STRATEGY_MAP = {
    "fedavg": CustomFedAvg,
    "fedprox": FedProxStrategy,
}


def load_config(config_path: str = "config.json") -> dict:
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        dict: Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        json.JSONDecodeError: If config file is invalid JSON
    """
    try:
        with open(config_path, "r") as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        print(f"❌ Configuration file {config_path} not found!")
        raise
    except json.JSONDecodeError as e:
        print(f"❌ Error parsing configuration file: {e}")
        raise


def save_metrics(
    strategy, 
    algorithm: str, 
    results_dir: str = "results"
) -> str:
    """
    Save training metrics to JSON file.
    
    Args:
        strategy: The FL strategy instance with metrics
        algorithm: Name of the algorithm (e.g., 'fedavg', 'fedprox')
        results_dir: Directory to save results
        
    Returns:
        str: Path to the saved metrics file
    """
    # Prepare metrics dictionary
    metrics_to_save = {
        "losses_distributed": getattr(strategy, "losses_distributed", []),
        "losses_centralized": getattr(strategy, "losses_centralized", []),
        "metrics_distributed_fit": getattr(strategy, "metrics_distributed_fit", []),
        "metrics_distributed": getattr(strategy, "metrics_distributed", []),
        "metrics_centralized": getattr(strategy, "metrics_centralized", []),
    }

    # Ensure the results directory exists
    os.makedirs(results_dir, exist_ok=True)

    # Generate output filename
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_file = os.path.join(results_dir, f"{algorithm}_metrics_{timestamp}.json")

    # Save metrics
    with open(output_file, "w") as f:
        json.dump(metrics_to_save, f, indent=2)

    return output_file


def main():
    """Main server execution function."""
    # Load configuration
    config = load_config()

    # Extract server parameters
    num_rounds = config.get("num_rounds", 3)
    server_address = config.get("server_address", "localhost:8080")
    min_clients = config.get("min_clients", 1)

    # Determine algorithm from command line or config
    if len(sys.argv) > 1:
        algorithm = sys.argv[1].lower()
    else:
        algorithm = config.get("algorithm", "fedavg").lower()

    # Validate and get strategy class
    strategy_class = STRATEGY_MAP.get(algorithm)
    if strategy_class is None:
        valid_algorithms = list(STRATEGY_MAP.keys())
        print(f"❌ Unknown algorithm: {algorithm}")
        print(f"   Choose from: {', '.join(valid_algorithms)}")
        sys.exit(1)

    print("=" * 60)
    print("🚀 Starting Federated Learning Server")
    print("=" * 60)
    print(f"Strategy: {algorithm.upper()}")
    print(f"Rounds: {num_rounds}")
    print(f"Min Clients: {min_clients}")
    print(f"Server Address: {server_address}")
    print("=" * 60)

    # Initialize strategy
    strategy = strategy_class(
        min_available_clients=min_clients,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
    )

    # Start server
    try:
        history = fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            client_manager=fl.server.SimpleClientManager(),
            strategy=strategy,
        )

        # Save metrics
        output_file = save_metrics(strategy, algorithm, config.get("results_dir", "results"))
        print(f"📊 Metrics saved to {output_file}")
        print("✅ Federated learning completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⚠️  Server stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()