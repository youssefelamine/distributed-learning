import flwr as fl
from typing import List, Tuple, Optional, Dict
from flwr.common import Parameters, Scalar, FitIns
from flwr.server.client_proxy import ClientProxy
import numpy as np
import json
from flwr.common import NDArrays


# Helper to convert Parameters to numpy arrays and back
def parameters_to_ndarrays(params: Parameters) -> List[np.ndarray]:
    return [np.frombuffer(t, dtype=np.float32) for t in params.tensors]


def ndarrays_to_parameters(ndarrays: List[np.ndarray]) -> Parameters:
    tensors = [t.tobytes() for t in ndarrays]
    return Parameters(tensors=tensors, tensor_type="numpy.ndarray")


class CustomFedAvg(fl.server.strategy.FedAvg):
    """FedAvg strategy with metrics recording"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.losses_distributed: List[Optional[float]] = []
        self.losses_centralized: List[Optional[float]] = []
        self.metrics_distributed_fit: List[Dict[str, Scalar]] = []
        self.metrics_distributed: List[Dict[str, Scalar]] = []
        self.metrics_centralized: List[Dict[str, Scalar]] = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, fl.common.FitRes]],
        failures
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        if not results:
            return None, {}

        weights = []
        num_examples = []
        losses = []
        accuracies = []
        cks = []

        for _, fit_res in results:
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            weights.append(ndarrays)
            num_examples.append(fit_res.num_examples)
            if fit_res.metrics:
                if "loss" in fit_res.metrics:
                    losses.append(fit_res.metrics["loss"])
                if "accuracy" in fit_res.metrics:
                    accuracies.append(fit_res.metrics["accuracy"])
                if "ck" in fit_res.metrics:
                    cks.append(fit_res.metrics["ck"])

        # Compute average weights
        total_examples = sum(num_examples)
        avg_weights = [np.zeros_like(w, dtype=np.float32) for w in weights[0]]
        for i in range(len(avg_weights)):
            for w, ne in zip([weight[i] for weight in weights], num_examples):
                avg_weights[i] += w * (ne / total_examples)

        avg_accuracy = None
        avg_ck = None  # Ensure avg_ck is always defined

        # Log losses and accuracies
        if losses:
            self.losses_distributed.append(float(np.mean(losses)))
        if accuracies:
            avg_accuracy = float(np.mean(accuracies))
            self.metrics_distributed_fit.append({"accuracy": avg_accuracy})
        if cks:
            avg_ck = float(np.mean(cks))
            self.metrics_distributed_fit[-1]["ck"] = avg_ck

        return ndarrays_to_parameters(avg_weights), {"loss": self.losses_distributed[-1], "accuracy": avg_accuracy, "ck": avg_ck}

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, fl.common.EvaluateRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:

        aggregated_loss, agg_metrics = super().aggregate_evaluate(server_round, results, failures)

        centralized_losses = []
        centralized_metrics = []

        for client, eval_res in results:
            if eval_res.metrics:
                centralized_metrics.append(eval_res.metrics)
                if eval_res.loss is not None:
                    centralized_losses.append(eval_res.loss)

        self.losses_centralized.append(float(np.mean(centralized_losses)) if centralized_losses else None)

        if centralized_metrics:
            avg_metrics = {
                key: float(np.mean([m[key] for m in centralized_metrics if key in m]))
                for key in centralized_metrics[0].keys()
            }
            self.metrics_centralized.append(avg_metrics)
            agg_metrics.update(avg_metrics)
        else:
            self.metrics_centralized.append({})

        if aggregated_loss is not None:
            agg_metrics["loss"] = aggregated_loss
        return aggregated_loss, agg_metrics


class FedProxStrategy(CustomFedAvg):
    """FedProx strategy — sends proximal coefficient to clients for local updates"""

    def __init__(self, mu: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.mu = mu

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Send proximal parameter mu to clients via fit instructions"""
        config = {"prox_mu": self.mu}
        fit_ins = FitIns(parameters, config)
        
        # Sample clients (use the same sampling logic as parent class)
        sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=min_num_clients)
        
        return [(client, fit_ins) for client in clients]