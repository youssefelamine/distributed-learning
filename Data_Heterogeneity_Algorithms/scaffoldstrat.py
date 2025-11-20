import flwr as fl
from flwr.common import EvaluateIns, EvaluateRes, FitIns, FitRes, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from functools import reduce

class ScaffoldStrategy(fl.server.strategy.Strategy):
    def __init__(
        self, 
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        evaluate_fn=None,
        on_fit_config_fn=None,
        on_evaluate_config_fn=None,
        accept_failures: bool = True,
        initial_parameters: Optional[Parameters] = None,
    ):
        super().__init__()
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients
        self.evaluate_fn = evaluate_fn
        self.on_fit_config_fn = on_fit_config_fn
        self.on_evaluate_config_fn = on_evaluate_config_fn
        self.accept_failures = accept_failures
        self.initial_parameters = initial_parameters
        
        # Scaffold-specific: Server control variate
        self.server_control = None
        self.client_controls = {}  # Store client control variates
        
    def initialize_parameters(self, client_manager) -> Optional[Parameters]:
        """Initialize global model parameters"""
        return self.initial_parameters
    
    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Configure the next round of training"""
        
        # Sample clients
        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)
        
        # Create fit instructions
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(server_round)
        
        # Add server control variate to config if available
        if self.server_control is not None:
            config["server_control"] = [param.tolist() for param in self.server_control]
        
        fit_ins = FitIns(parameters, config)
        
        # Return client/instruction pairs
        return [(client, fit_ins) for client in clients]
    
    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, EvaluateIns]]:
        """Configure the next round of evaluation"""
        
        if self.fraction_evaluate == 0.0:
            return []
        
        # Sample clients for evaluation
        sample_size, min_num_clients = self.num_evaluation_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)
        
        # Create evaluate instructions
        config = {}
        if self.on_evaluate_config_fn is not None:
            config = self.on_evaluate_config_fn(server_round)
        
        evaluate_ins = EvaluateIns(parameters, config)
        
        # Return client/instruction pairs
        return [(client, evaluate_ins) for client in clients]
    
    def aggregate_fit(
        self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[BaseException]
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate training results using Scaffold algorithm"""
        
        if not results:
            return None, {}
        
        # Extract parameters, client controls, and parameter differences
        parameters_list = []
        client_controls_list = []
        param_diffs_list = []
        num_examples_list = []
        
        for client_proxy, fit_res in results:
            parameters_list.append(fl.common.parameters_to_ndarrays(fit_res.parameters))
            num_examples_list.append(fit_res.num_examples)
            
            # Extract client control and parameter difference from metrics
            if "client_control" in fit_res.metrics:
                client_controls_list.append(fit_res.metrics["client_control"])
                self.client_controls[client_proxy.cid] = fit_res.metrics["client_control"]
            
            if "param_diff" in fit_res.metrics:
                param_diffs_list.append(fit_res.metrics["param_diff"])
        
        # Aggregate parameters using weighted average
        aggregated_parameters = self._weighted_average(parameters_list, num_examples_list)
        
        # Update server control variate
        if param_diffs_list and client_controls_list:
            self._update_server_control(param_diffs_list, client_controls_list, num_examples_list)
        
        # Convert back to Parameters
        aggregated_parameters_proto = fl.common.ndarrays_to_parameters(aggregated_parameters)
        
        # Aggregate metrics
        aggregated_metrics = self._aggregate_metrics(results)
        
        return aggregated_parameters_proto, aggregated_metrics
    
    def aggregate_evaluate(
        self, server_round: int, results: List[Tuple[ClientProxy, EvaluateRes]], failures: List[BaseException]
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation results"""
        
        if not results:
            return None, {}
        
        # Aggregate loss
        losses = [r.loss for _, r in results]
        examples = [r.num_examples for _, r in results]
        
        # Weighted average loss
        aggregated_loss = sum(l * n for l, n in zip(losses, examples)) / sum(examples)
        
        # Aggregate metrics
        aggregated_metrics = {}
        if results:
            # Aggregate accuracy
            accuracies = []
            for _, evaluate_res in results:
                if "accuracy" in evaluate_res.metrics:
                    accuracies.append((evaluate_res.metrics["accuracy"], evaluate_res.num_examples))
            
            if accuracies:
                total_examples = sum(n for _, n in accuracies)
                weighted_accuracy = sum(acc * n for acc, n in accuracies) / total_examples
                aggregated_metrics["accuracy"] = weighted_accuracy
        
        return aggregated_loss, aggregated_metrics
    
    def _weighted_average(self, parameters_list: List[List[np.ndarray]], weights: List[int]) -> List[np.ndarray]:
        """Compute weighted average of parameters"""
        
        total_weight = sum(weights)
        
        # Initialize result with zeros
        if not parameters_list:
            return []
        
        num_layers = len(parameters_list[0])
        weighted_params = [np.zeros_like(parameters_list[0][i]) for i in range(num_layers)]
        
        # Compute weighted sum
        for params, weight in zip(parameters_list, weights):
            for i, layer_params in enumerate(params):
                weighted_params[i] += layer_params * (weight / total_weight)
        
        return weighted_params
    
    def _update_server_control(
        self, 
        param_diffs_list: List[List[np.ndarray]], 
        client_controls_list: List[List[np.ndarray]],
        weights: List[int]
    ):
        """Update server control variate"""
        
        if not param_diffs_list:
            return
        
        # Initialize server control if not exists
        if self.server_control is None:
            self.server_control = [np.zeros_like(layer) for layer in param_diffs_list[0]]
        
        # Compute weighted average of client control differences
        total_weight = sum(weights)
        control_diff = [np.zeros_like(layer) for layer in self.server_control]
        
        for param_diffs, client_controls, weight in zip(param_diffs_list, client_controls_list, weights):
            for i, (param_diff, client_control) in enumerate(zip(param_diffs, client_controls)):
                # Approximate control difference contribution
                control_diff[i] += client_control * (weight / total_weight)
        
        # Update server control variate
        num_clients = len(param_diffs_list)
        for i in range(len(self.server_control)):
            self.server_control[i] += (1.0 / num_clients) * control_diff[i]
    
    def _aggregate_metrics(self, results: List[Tuple[ClientProxy, FitRes]]) -> Dict[str, Scalar]:
        """Aggregate metrics from fit results"""
        aggregated_metrics = {}
        
        if not results:
            return aggregated_metrics
        
        # Calculate total examples
        total_examples = sum(fit_res.num_examples for _, fit_res in results)
        
        # Aggregate metrics that exist in results
        metric_names = set()
        for _, fit_res in results:
            metric_names.update(fit_res.metrics.keys())
        
        for metric_name in metric_names:
            if metric_name not in ["client_control", "param_diff"]:  # Skip internal Scaffold metrics
                metric_values = []
                for _, fit_res in results:
                    if metric_name in fit_res.metrics:
                        metric_values.append((fit_res.metrics[metric_name], fit_res.num_examples))
                
                if metric_values:
                    weighted_metric = sum(val * weight for val, weight in metric_values) / total_examples
                    aggregated_metrics[metric_name] = weighted_metric
        
        return aggregated_metrics
    
    def num_fit_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Return sample size and required number of clients for training"""
        num_clients = int(num_available_clients * self.fraction_fit)
        return max(num_clients, self.min_fit_clients), self.min_available_clients
    
    def num_evaluation_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Return sample size and required number of clients for evaluation"""
        num_clients = int(num_available_clients * self.fraction_evaluate)
        return max(num_clients, self.min_evaluate_clients), self.min_available_clients
    
    def evaluate(
        self,
        server_round: int,
        parameters: Parameters,
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        # No centralized evaluation implemented
        return None