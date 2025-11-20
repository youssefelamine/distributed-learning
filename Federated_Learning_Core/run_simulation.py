#!/usr/bin/env python3
"""
Federated Learning Simulation Runner

This script orchestrates the complete federated learning simulation process:
1. Data generation and partitioning
2. Server startup
3. Client management
4. Results collection and analysis

Usage:
    python run_simulation.py [--config config.json] [--mode single|comparison]
"""

import os
import sys
import json
import time
import signal
import argparse
import subprocess
import threading
from datetime import datetime
from typing import List, Optional, Dict, Any
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('simulation.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class FederatedLearningSimulation:
    def __init__(self, config_path: str = "config.json"):
        """Initialize the FL simulation with configuration."""
        self.config_path = config_path
        self.config = self.load_config()
        self.processes: List[subprocess.Popen] = []
        self.server_process: Optional[subprocess.Popen] = None
        self.client_processes: List[subprocess.Popen] = []
        self.simulation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create results directory
        results_dir = self.config.get("results_dir", "results")
        os.makedirs(results_dir, exist_ok=True)
        
        logger.info(f"🚀 Initialized FL Simulation with ID: {self.simulation_id}")
        
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file."""
        try:
            with open(self.config_path, 'r') as f:
                config = json.load(f)
            logger.info(f"📋 Loaded configuration from {self.config_path}")
            return config
        except FileNotFoundError:
            logger.error(f"❌ Configuration file {self.config_path} not found!")
            sys.exit(1)
        except json.JSONDecodeError as e:
            logger.error(f"❌ Invalid JSON in configuration file: {e}")
            sys.exit(1)
    
    def validate_config(self) -> bool:
        """Validate the configuration parameters."""
        required_fields = ["num_rounds", "num_clients", "server_address"]
        for field in required_fields:
            if field not in self.config:
                logger.error(f"❌ Missing required configuration field: {field}")
                return False
        
        if self.config["num_clients"] < 1:
            logger.error("❌ Number of clients must be at least 1")
            return False
            
        if self.config["num_rounds"] < 1:
            logger.error("❌ Number of rounds must be at least 1")
            return False
            
        logger.info("✅ Configuration validation passed")
        return True
    
    def generate_data(self) -> bool:
        """Generate distributed datasets for clients."""
        logger.info("📊 Generating distributed datasets...")
        
        try:
            cmd = [sys.executable, "generatedata.py", "--config", self.config_path]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                logger.info("✅ Data generation completed successfully")
                if result.stdout:
                    logger.info(f"Data generation output: {result.stdout.strip()}")
                return True
            else:
                logger.error(f"❌ Data generation failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("❌ Data generation timed out after 5 minutes")
            return False
        except Exception as e:
            logger.error(f"❌ Error during data generation: {e}")
            return False
    
    def start_server(self) -> bool:
        """Start the federated learning server."""
        logger.info("🖥️  Starting FL server...")
        
        try:
            # Start server in background
            self.server_process = subprocess.Popen(
                [sys.executable, "server2.py"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            # Give server time to start
            time.sleep(3)
            
            # Check if server is still running
            if self.server_process.poll() is None:
                logger.info(f"✅ Server started successfully (PID: {self.server_process.pid})")
                return True
            else:
                stdout, stderr = self.server_process.communicate()
                logger.error(f"❌ Server failed to start: {stderr}")
                return False
                
        except Exception as e:
            logger.error(f"❌ Error starting server: {e}")
            return False
    
    def start_clients(self) -> bool:
        """Start all federated learning clients."""
        num_clients = self.config["num_clients"]
        logger.info(f"👥 Starting {num_clients} FL clients...")
        
        def start_client(client_id: int) -> subprocess.Popen:
            """Start a single client."""
            try:
                env = os.environ.copy()
                env["CLIENT_ID"] = str(client_id)
                
                process = subprocess.Popen(
                    [sys.executable, "-c", f"""
import flwr as fl
from client import create_client
import os

client_id = os.environ.get('CLIENT_ID', '0')
client = create_client(client_id)
server_address = "{self.config['server_address']}"
fl.client.start_numpy_client(server_address=server_address, client=client)
"""],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env
                )
                
                logger.info(f"✅ Client {client_id} started (PID: {process.pid})")
                return process
                
            except Exception as e:
                logger.error(f"❌ Error starting client {client_id}: {e}")
                return None
        
        # Start all clients
        for i in range(num_clients):
            client_process = start_client(i)
            if client_process:
                self.client_processes.append(client_process)
            else:
                logger.warning(f"⚠️  Failed to start client {i}")
        
        if len(self.client_processes) >= self.config.get("min_clients", 1):
            logger.info(f"✅ Started {len(self.client_processes)} clients successfully")
            return True
        else:
            logger.error(f"❌ Not enough clients started. Required: {self.config.get('min_clients', 1)}, Started: {len(self.client_processes)}")
            return False
    
    def monitor_simulation(self) -> bool:
        """Monitor the simulation progress."""
        num_rounds = self.config["num_rounds"]
        logger.info(f"📊 Monitoring simulation progress for {num_rounds} rounds...")
        
        # Estimate time per round (rough approximation)
        estimated_time_per_round = 30  # seconds
        total_estimated_time = num_rounds * estimated_time_per_round
        
        logger.info(f"⏱️  Estimated total time: {total_estimated_time // 60} minutes {total_estimated_time % 60} seconds")
        
        start_time = time.time()
        
        # Wait for server to complete
        if self.server_process:
            try:
                # Wait for server with timeout
                timeout = total_estimated_time + 300  # Add 5 minutes buffer
                self.server_process.wait(timeout=timeout)
                
                elapsed_time = time.time() - start_time
                logger.info(f"✅ Simulation completed in {elapsed_time:.1f} seconds")
                
                # Get server output
                stdout, stderr = self.server_process.communicate()
                if stdout:
                    logger.info(f"Server output: {stdout}")
                if stderr:
                    logger.warning(f"Server stderr: {stderr}")
                
                return True
                
            except subprocess.TimeoutExpired:
                logger.error("❌ Simulation timed out")
                return False
        else:
            logger.error("❌ No server process to monitor")
            return False
    
    def cleanup_processes(self):
        """Clean up all running processes."""
        logger.info("🧹 Cleaning up processes...")
        
        # Terminate clients first
        for i, client in enumerate(self.client_processes):
            if client and client.poll() is None:
                try:
                    client.terminate()
                    client.wait(timeout=5)
                    logger.info(f"✅ Client {i} terminated")
                except subprocess.TimeoutExpired:
                    client.kill()
                    logger.warning(f"⚠️  Client {i} forcefully killed")
                except Exception as e:
                    logger.error(f"❌ Error terminating client {i}: {e}")
        
        # Terminate server
        if self.server_process and self.server_process.poll() is None:
            try:
                self.server_process.terminate()
                self.server_process.wait(timeout=10)
                logger.info("✅ Server terminated")
            except subprocess.TimeoutExpired:
                self.server_process.kill()
                logger.warning("⚠️  Server forcefully killed")
            except Exception as e:
                logger.error(f"❌ Error terminating server: {e}")
    
    def find_results_file(self) -> Optional[str]:
        """Find the most recent results file."""
        results_files = [f for f in os.listdir('.') if f.startswith('fl_metrics_') and f.endswith('.json')]
        if results_files:
            # Sort by modification time and return the most recent
            results_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            return results_files[0]
        return None
    
    def organize_results(self, results_file: Optional[str]) -> Optional[str]:
        """Move results file to results directory and rename appropriately."""
        if not results_file or not os.path.exists(results_file):
            logger.warning("⚠️  No results file found to organize")
            return None
        
        results_dir = self.config.get("results_dir", "results")
        os.makedirs(results_dir, exist_ok=True)
        
        # Create new filename with simulation info
        config_name = os.path.splitext(os.path.basename(self.config_path))[0]
        new_filename = f"results_{config_name}_{self.simulation_id}.json"
        new_path = os.path.join(results_dir, new_filename)
        
        try:
            # Copy the file to results directory
            import shutil
            shutil.copy2(results_file, new_path)
            
            # Remove original file
            os.remove(results_file)
            
            logger.info(f"📁 Results organized to: {new_path}")
            return new_path
            
        except Exception as e:
            logger.error(f"❌ Error organizing results file: {e}")
            return results_file
    
    def print_summary(self, results_file: Optional[str] = None):
        """Print simulation summary."""
        logger.info("=" * 60)
        logger.info("📈 SIMULATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Simulation ID: {self.simulation_id}")
        logger.info(f"Configuration: {self.config_path}")
        logger.info(f"Number of rounds: {self.config['num_rounds']}")
        logger.info(f"Number of clients: {self.config['num_clients']}")
        logger.info(f"Dataset: {self.config.get('dataset_name', 'FashionMNIST')}")
        logger.info(f"Alpha (Dirichlet): {self.config.get('alpha_dirichlet', 1.0)}")
        
        if results_file:
            logger.info(f"Results saved to: {results_file}")
            
            # Try to load and show final metrics
            try:
                with open(results_file, 'r') as f:
                    results = json.load(f)
                
                final_distributed_loss = results.get("losses_distributed", [])[-1] if results.get("losses_distributed") else None
                final_centralized_loss = results.get("losses_centralized", [])[-1] if results.get("losses_centralized") else None
                final_accuracy = None
                
                if results.get("metrics_distributed_fit"):
                    final_metrics = results["metrics_distributed_fit"][-1]
                    final_accuracy = final_metrics.get("accuracy")
                
                if final_distributed_loss:
                    logger.info(f"Final distributed loss: {final_distributed_loss:.4f}")
                if final_centralized_loss:
                    logger.info(f"Final centralized loss: {final_centralized_loss:.4f}")
                if final_accuracy:
                    logger.info(f"Final accuracy: {final_accuracy:.4f}")
                    
            except Exception as e:
                logger.warning(f"Could not parse results file: {e}")
        
        logger.info("=" * 60)
    
    def run(self) -> bool:
        """Run the complete federated learning simulation."""
        logger.info("🎯 Starting Federated Learning Simulation")
        
        # Validate configuration
        if not self.validate_config():
            return False
        
        try:
            # Step 1: Generate data
            if not self.generate_data():
                return False
            
            # Step 2: Start server
            if not self.start_server():
                return False
            
            # Step 3: Start clients
            if not self.start_clients():
                self.cleanup_processes()
                return False
            
            # Step 4: Monitor simulation
            success = self.monitor_simulation()
            
            # Step 5: Cleanup
            self.cleanup_processes()
            
            # Step 6: Find and organize results
            results_file = self.find_results_file()
            organized_results = self.organize_results(results_file)
            self.print_summary(organized_results)
            
            return success
            
        except KeyboardInterrupt:
            logger.info("🛑 Simulation interrupted by user")
            self.cleanup_processes()
            return False
        except Exception as e:
            logger.error(f"❌ Unexpected error during simulation: {e}")
            self.cleanup_processes()
            return False


def run_comparison(config1: str, config2: str, fig_dir: str = "comparison_figures"):
    """Run comparison between two different configurations."""
    logger.info("🔄 Running comparison simulation")
    
    # Run first simulation
    logger.info("Running first configuration...")
    sim1 = FederatedLearningSimulation(config1)
    success1 = sim1.run()
    results1 = sim1.find_results_file()
    organized_results1 = sim1.organize_results(results1)
    
    if not success1:
        logger.error("❌ First simulation failed")
        return False
    
    # Run second simulation
    logger.info("Running second configuration...")
    sim2 = FederatedLearningSimulation(config2)
    success2 = sim2.run()
    results2 = sim2.find_results_file()
    organized_results2 = sim2.organize_results(results2)
    
    if not success2:
        logger.error("❌ Second simulation failed")
        return False
    
    # Compare results
    if organized_results1 and organized_results2:
        logger.info("📊 Generating comparison analysis...")
        try:
            cmd = [
                sys.executable, "analyze_results.py",
                organized_results1, organized_results2,
                "--fig_dir", fig_dir,
                "--title", "Configuration_Comparison"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                logger.info(f"✅ Comparison analysis saved to {fig_dir}")
                print(result.stdout)
            else:
                logger.error(f"❌ Comparison analysis failed: {result.stderr}")
                
        except Exception as e:
            logger.error(f"❌ Error during comparison analysis: {e}")
    
    return True


def signal_handler(signum, frame):
    """Handle interrupt signals gracefully."""
    logger.info("🛑 Received interrupt signal, cleaning up...")
    sys.exit(0)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Federated Learning Simulation Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_simulation.py                           # Run with default config.json
  python run_simulation.py --config my_config.json  # Run with custom config
  python run_simulation.py --mode comparison --config1 config1.json --config2 config2.json
        """
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.json",
        help="Path to configuration file (default: config.json)"
    )
    
    parser.add_argument(
        "--mode",
        choices=["single", "comparison"],
        default="single",
        help="Simulation mode: single run or comparison (default: single)"
    )
    
    parser.add_argument(
        "--config1",
        type=str,
        help="First configuration file for comparison mode"
    )
    
    parser.add_argument(
        "--config2", 
        type=str,
        help="Second configuration file for comparison mode"
    )
    
    parser.add_argument(
        "--fig_dir",
        type=str,
        default="comparison_figures",
        help="Directory for comparison figures (default: comparison_figures)"
    )
    
    args = parser.parse_args()
    
    # Set up signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run simulation based on mode
    if args.mode == "single":
        simulation = FederatedLearningSimulation(args.config)
        success = simulation.run()
        sys.exit(0 if success else 1)
        
    elif args.mode == "comparison":
        if not args.config1 or not args.config2:
            logger.error("❌ Comparison mode requires --config1 and --config2 arguments")
            sys.exit(1)
        
        success = run_comparison(args.config1, args.config2, args.fig_dir)
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()