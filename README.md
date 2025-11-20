# Distributed Learning Repository

This repository contains three separate research/demo projects related to federated learning and robustness. Each project is self-contained inside its own directory and includes code, data helpers, and a detailed readme file.

Top-level structure
- `Adversarial_Attacks_Robustness/` — experiments and tools exploring adversarial attacks and robustness in federated learning.
- `Data_Heterogeneity_Algorithms/` — experiments comparing federated algorithms under data heterogeneity (FedAvg, FedProx, SCAFFOLD, etc.).
- `Federated_Learning_Core/` — core/foundation code for federated learning simulations and related utilities.

Quick summary of each project

1) Adversarial_Attacks_Robustness
- Purpose: Evaluate the impact of adversarial attacks on federated learning and test robust aggregation strategies (FedAvg, Krum, FedMedian, etc.).
- Key files:
  - `fedavg_server.py`, `krum_server.py`, `fedmedian_server.py` — server implementations for different aggregation rules.
  - `client_attack.py`, `run_attack_client.py` — client-side attack code and runners.
  - `generatedata.py`, `loaddata.py` — data generation/loading utilities.
  - `model.py` — model definitions used in experiments.
  - `compare_results.py` — scripts to compare and plot results.
- Data and outputs:
  - `data/` contains dataset folders (e.g., `FashionMNIST/`).
  - `distributed_data/` contains per-client splits (`client_0.npz`, ...).
  - `results/` contains JSON result files and `figures/` holds plots.


2) Data_Heterogeneity_Algorithms
- Purpose: Compare federated optimization algorithms under heterogeneous client data distributions (FedAvg, FedProx, SCAFFOLD, etc.).
- Key files:
  - `run_fedavgclient.py`, `run_fedproxclient.py` — example client runners.
  - `server.py`, `scaffoldserver.py` — server implementations.
  - `generatedata.py` — build the non-iid data splits used in experiments.
  - `analyze_results.py`, `analyze1.py` — result summarization and plotting.
  - `config.json` — experiment configuration.
- Data and outputs:
  - `clients/` holds serialized client models.
  - `results/` and `figures/` contain outputs from experiments.


3) Federated_Learning_Core
- Purpose: Core simulation utilities and lighter-weight experiments for federated learning research; useful as a starting point for custom simulations.
- Key files:
  - `run_simulation.py`, `run_client2.py` — example runners for simulations.
  - `server2.py`, `client2.py` — core server/client implementations.
  - `generatedata.py` — tools for dataset splitting and preprocessing.
- Data and outputs:
  - `clients/`, `data/`, `figures/`, `results/` — similar layout as the other projects.

General setup recommendations
- Use Python 3.8+ (3.9 or 3.10 recommended). Create a virtual environment per project to avoid dependency conflicts.
- Each project includes a `requirements.txt`. Install per-project requirements before running that project's scripts.

