import sys
import argparse
import json
import torch
from fedproxclient import FedProxClient, load_data

def main():
    parser = argparse.ArgumentParser(description="Run Flower PyTorch client")
    parser.add_argument(
        "client_id",
        type=int,
        help="Client ID (integer, e.g., 0, 1, 2, ...)",
    )
    parser.add_argument(
        "--server_address",
        type=str,
        default="localhost:8080",
        help="Server address (default: localhost:8080)",
    )
    args = parser.parse_args()

    print(f"🧲 Starting FedProx client {args.client_id}")
    print(f"🔗 Connecting to server at {args.server_address}")

    with open("config.json", "r") as f:
        config = json.load(f)
    total_clients = config.get("total_clients", 1)
    batch_size = config.get("batch_size", 32)
    mu = config.get("fedprox", {}).get("mu", 0.01)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = load_data(args.client_id, total_clients, batch_size)
    client = FedProxClient(train_loader, test_loader, device, config, mu)
    try:
        import flwr as fl
        fl.client.start_numpy_client(
            server_address=args.server_address,
            client=client
        )
    except KeyboardInterrupt:
        print(f"\n👋 FedProx Client {args.client_id} shutting down...")
    except Exception as e:
        print(f"❌ Error in FedProx client {args.client_id}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()