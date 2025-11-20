import flwr as fl
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from flwr.common import Parameters, FitRes, EvaluateRes, Scalar
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy

# Custom strategy to record centralized and distributed metrics
class CustomFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.losses_distributed: List[float] = []
        self.losses_centralized: List[float] = []
        self.metrics_distributed_fit: List[Dict[str, Scalar]] = []
        self.metrics_distributed: List[Dict[str, Scalar]] = []
        self.metrics_centralized: List[Dict[str, Scalar]] = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:

        aggregated_parameters, agg_metrics = super().aggregate_fit(server_round, results, failures)

        distributed_losses = []
        distributed_metrics = []

        for client, fit_res in results:
            if fit_res.metrics:
                distributed_metrics.append(fit_res.metrics)
                if "loss" in fit_res.metrics:
                    distributed_losses.append(fit_res.metrics["loss"])

        self.losses_distributed.append(float(np.mean(distributed_losses)) if distributed_losses else None)

        if distributed_metrics:
            avg_metrics = {
                key: float(np.mean([m[key] for m in distributed_metrics if key in m]))
                for key in distributed_metrics[0].keys()
            }
            self.metrics_distributed_fit.append(avg_metrics)
        else:
            self.metrics_distributed_fit.append({})

        return aggregated_parameters, agg_metrics

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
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
        else:
            self.metrics_centralized.append({})

        agg_metrics["loss"] = aggregated_loss
        return aggregated_loss, agg_metrics


# Main server start logic
if __name__ == "__main__":
    with open("config.json", "r") as f:
        config = json.load(f)

    NUM_ROUNDS = config.get("num_rounds", 3)
    SERVER_ADDRESS = config.get("server_address", "localhost:8080")
    MIN_CLIENTS = config.get("min_clients", 1)

    client_manager = fl.server.SimpleClientManager()

    strategy = CustomFedAvg(
        min_available_clients=MIN_CLIENTS,
        min_fit_clients=MIN_CLIENTS,
        min_evaluate_clients=MIN_CLIENTS,
    )

    # Start the Flower server
    history = fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        client_manager=client_manager,
        strategy=strategy,
    )

    # Save metrics to file
    metrics_to_save = {
        "losses_distributed": strategy.losses_distributed,
        "losses_centralized": strategy.losses_centralized,
        "metrics_distributed_fit": strategy.metrics_distributed_fit,
        "metrics_distributed": [],
        "metrics_centralized": strategy.metrics_centralized,
    }

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_file = f"fl_metrics_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(metrics_to_save, f, indent=2)

    print(f"📊 Federated training metrics saved to {output_file}")