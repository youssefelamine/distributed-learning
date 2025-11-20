import flwr as fl
from flwr.common import Parameters, Scalar
from flwr.server.strategy import Strategy
from typing import Dict, List, Optional, Tuple, Union
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy

class FedAvgStrategy(fl.server.strategy.Strategy):
    """Implements Federated Averaging (FedAvg) strategy."""

    def __init__(self):
        super().__init__()

    def initialize_parameters(self, client_manager: ClientManager) -> Optional[Parameters]:
        """Initialize global model parameters."""
        return None  # Optional: Load pretrained parameters if needed

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager: ClientManager) -> List[Tuple[ClientProxy, fl.common.FitIns]]:
        """Configure clients for training."""
        clients = client_manager.sample(num_clients=2)
        instructions = [fl.common.FitIns(parameters, {})]
        return [(client, instructions[0]) for client in clients]

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, fl.common.FitRes]], failures: List[Union[Tuple[ClientProxy, fl.common.FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate trained parameters using FedAvg."""
        parameters_list = [res.parameters for _, res in results]
        aggregated_parameters = fl.common.ndarrays_to_parameters(parameters_list)
        return aggregated_parameters, {}

    def configure_evaluate(self, server_round: int, parameters: Parameters, client_manager: ClientManager) -> List[Tuple[ClientProxy, fl.common.EvaluateIns]]:
        """Configure clients for evaluation."""
        clients = client_manager.sample(num_clients=2)
        instructions = [fl.common.EvaluateIns(parameters, {})]
        return [(client, instructions[0]) for client in clients]

    def aggregate_evaluate(self, server_round: int, results: List[Tuple[ClientProxy, fl.common.EvaluateRes]], failures: List[Union[Tuple[ClientProxy, fl.common.EvaluateRes], BaseException]]) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation results (loss, accuracy)."""
        losses = [res.loss for _, res in results]
        avg_loss = sum(losses) / len(losses) if losses else None
        return avg_loss, {}

    def evaluate(self, server_round: int, parameters: Parameters) -> Optional[float]:
        """Dummy evaluation method to prevent abstract class instantiation error."""
        return None
