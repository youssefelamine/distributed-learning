# run_client.py

import sys
import flwr as fl
from client2 import create_client
import argparse

def main():
    parser = argparse.ArgumentParser(description="Run Flower PyTorch client")
    parser.add_argument(
        "client_id", 
        type=str, 
        help="Client ID (e.g., '0', '1', etc.)"
    )
    parser.add_argument(
        "--server_address", 
        type=str, 
        default="localhost:8080",
        help="Server address (default: localhost:8080)"
    )
    
    args = parser.parse_args()
    
    print(f"🚀 Starting Flower client {args.client_id}")
    print(f"🔗 Connecting to server at {args.server_address}")
    
    try:
        client = create_client(args.client_id)
        fl.client.start_numpy_client(
            server_address=args.server_address,
            client=client
        )
    except KeyboardInterrupt:
        print(f"\n👋 Client {args.client_id} shutting down...")
    except Exception as e:
        print(f"❌ Error in client {args.client_id}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()