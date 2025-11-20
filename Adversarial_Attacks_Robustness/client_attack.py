import flwr as fl
import torch
import numpy as np
from flwr.common import (
    GetPropertiesIns, GetPropertiesRes,
    GetParametersIns, GetParametersRes,
    FitIns, FitRes, Status, Code,
    EvaluateIns, EvaluateRes,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from typing import List

class AttackClient(fl.client.Client):
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader,
        test_loader,
        device: torch.device,
        attack_type: str = "data",
        num_classes: int = 10,
        model_attack_factor: float = 3.0,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.attack_type = attack_type
        self.num_classes = num_classes
        self.model_attack_factor = model_attack_factor

    # --- Flower protocol methods ---

    def get_properties(self, ins: GetPropertiesIns) -> GetPropertiesRes:
        return GetPropertiesRes(
            status=Status(code=Code.OK, message="Success"),
            properties={"device": str(self.device)}
        )

    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        return GetParametersRes(
            status=Status(code=Code.OK, message="Success"),
            parameters=ndarrays_to_parameters(self._get_model_parameters())
        )

    def fit(self, ins: FitIns) -> FitRes:
        self._set_model_parameters(parameters_to_ndarrays(ins.parameters))
        lr = float(ins.config.get("learning_rate", 0.01))
        self._train_one_epoch(lr)
        updated_weights = self._get_model_parameters()

        if self.attack_type == "model":
            updated_weights = self._apply_model_attack(ins.parameters, updated_weights)

        avg_loss, accuracy = self._evaluate(self.test_loader)
        return FitRes(
            status=Status(code=Code.OK, message="Success"),
            parameters=ndarrays_to_parameters(updated_weights),
            num_examples=len(self.train_loader.dataset),
            metrics={"FL_loss": float(avg_loss), "FL_accuracy": float(accuracy)},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        self._set_model_parameters(parameters_to_ndarrays(ins.parameters))
        avg_loss, accuracy = self._evaluate(self.test_loader)
        return EvaluateRes(
            status=Status(code=Code.OK, message="Success"),
            loss=float(avg_loss),
            num_examples=len(self.test_loader.dataset),
            metrics={"FL_accuracy": float(accuracy)},
        )

    # --- Internal helper methods ---

    def _train_one_epoch(self, lr: float):
        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)
        criterion = torch.nn.CrossEntropyLoss()
        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)
            if self.attack_type == "data":
                target = (target + 1) % self.num_classes
            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

    def _apply_model_attack(self, original_parameters, updated_weights):
        old_weights = parameters_to_ndarrays(original_parameters)
        update = [new - old for new, old in zip(updated_weights, old_weights)]
        poisoned_update = [u * self.model_attack_factor for u in update]
        attacked_weights = [old + pu for old, pu in zip(old_weights, poisoned_update)]
        # Optional: clip to avoid extreme values
        return [np.clip(w, -1e3, 1e3) for w in attacked_weights]

    def _evaluate(self, loader):
        self.model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                total_loss += criterion(output, target).item() * data.size(0)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += data.size(0)
        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0
        return avg_loss, accuracy

    def _get_model_parameters(self) -> List[np.ndarray]:
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def _set_model_parameters(self, parameters: List[np.ndarray]) -> None:
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v).to(self.device) for k, v in params_dict}
        self.model.load_state_dict(state_dict)