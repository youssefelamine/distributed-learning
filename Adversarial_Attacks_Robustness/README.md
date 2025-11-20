# Federated Learning — Adversarial Attacks & Robustness 

Federated Learning (FL) offers strong privacy advantages by keeping training data decentralized and reducing the risks of central data collection. However, this same decentralization introduces new security vulnerabilities due to the limited observability and control of local client updates.

Unlike centralized training—where the server manages all computations—FL delegates learning to numerous edge clients that may be unreliable, compromised, or even adversarial. This opens the door to **poisoning attacks**, where malicious clients attempt to disrupt global training or force targeted misclassifications.

These attacks can take two main forms:

- **Data poisoning:** Clients corrupt their local training data (e.g., by flipping labels or embedding triggers).
- **Model poisoning:** Clients directly tamper with the model updates before sending them to the server.



The focus is on **security in Federated Learning** — exploring adversarial impacts and evaluating robust defenses. Two resilient aggregation strategies are studied:

- **FedMedian:** Uses coordinate-wise medians to filter out extreme or outlier updates.
- **Krum:** Selects the most representative update based on distance metrics to resist Byzantine (malicious) clients.

The goal of this session is to:
1. Measure how malicious behaviors degrade FL performance.
2. Evaluate how well different aggregation strategies withstand such attacks.
3. Explore trade-offs between robustness and model fairness under non-IID conditions (controlled via the Dirichlet α parameter).

***

## Code Structure Overview

### Reused Modules

- **`generate_data.py` / `load_data.py`**  
  Handle the downloading, transformation, and partitioning of the FashionMNIST dataset across clients using a Dirichlet distribution to simulate non-IID data.

- **`model.py`**  
  Defines `CustomFashionModel`, a simple CNN architecture for the FashionMNIST classification task.

- **`client_manager.py`**  
  Coordinates multiple clients, managing their registration, initialization, and connection to the federated server.

- **`fedavg_server.py`**  
  Runs a Flower server implementing **FedAvg**, serving as the baseline aggregation approach.

### New & Updated Modules

- **`strategies.py`**  
  Extended from the base FedAvg implementation to include:
  - **FedMedian:** Coordinate-wise median aggregation for outlier resistance.
  - **Krum:** Selects the client update most similar to the majority, reducing susceptibility to poisoned gradients.

- **`fedmedian_server.py` / `krum_server.py`**  
  Dedicated Flower servers running the above strategies for isolated comparative experiments.

- **`attack_client.py`**  
  Defines the **AttackClient**, an extended Flower client supporting malicious behaviors:
  - `attack_type = "data"` — Data poisoning via label-flipping.
  - `attack_type = "model"` — Model poisoning via scaled or perturbed weight deltas.
  - Includes clipping to constrain extreme updates and methods for training, testing, and parameter exchange.

- **`run_attack_client.py`**  
  Launches AttackClients with specific configurations:
  - Loads partitioned data per client ID.
  - Initializes client with chosen attack type.
  - Establishes connection to the server (default: `localhost:8081`).
  - Accepts two arguments: `attack_type` (`"model"` or `"none"`) and `client_id`.

- **`run_client.py`**  
  Centralized launcher automating the spawning of multiple clients:
  - Randomly designates a subset as malicious based on a defined `MALICIOUS_RATIO`.
  - Launches clients as subprocesses with appropriate attack configurations.
  - Manages startup delays to reduce concurrency overhead and waits for all clients to finish.

### Round Execution Summary

1. Each client loads its partitioned data and trains locally.
2. Malicious clients apply designated attacks (data or model poisoning).
3. Clients send updates to the server.
4. The server aggregates updates using FedAvg, FedMedian, or Krum.
5. Global evaluation metrics (accuracy, loss) are computed and logged per round.

Results are serialized in the `results/` directory for later analysis.

***

## Experimental Setup

### Default Configuration

| Parameter | Value |
|------------|--------|
| Number of Clients | 8 |
| Number of Rounds | 15 |
| Dirichlet Alpha (non-IID level) | 1 |
| Local Epochs | 1 |
| Learning Rate | 0.01 |
| Batch Size | 64 |

These defaults provide a consistent baseline for measuring robustness under different attack intensities and data distributions.

***

## Experiments and Results

### 1. FedAvg (Baseline)

FedAvg serves as a baseline to measure the natural vulnerability of standard aggregation methods under attack.

#### Observations

- **Data Poisoning:** Accuracy declines sharply as the ratio of malicious clients increases.  
- **Model Poisoning:** Global accuracy collapses even faster, as poisoned updates are fully integrated.

FedAvg lacks any filtering and thus performs poorly under both attack types—motivating the need for robust defenses.

***

### 2. FedMedian

FedMedian aggregates updates via coordinate-wise medians, reducing the influence of outliers.

#### Observations

- At **25% malicious clients**, FedMedian performs nearly as well as the clean baseline for both data and model poisoning.  
- At **50% malicious clients**, performance begins to degrade:
  - **Data poisoning:** Noticeable accuracy drop.
  - **Model poisoning:** Instability and collapse in convergence.

FedMedian demonstrates solid robustness at moderate attack levels but fails when half the clients are compromised.

***

### 3. Krum

Krum selects the client update most consistent with the majority, minimizing the effect of malicious clients.

#### Observations

- Performs exceptionally well under both **data** and **model poisoning** attacks.
- Maintains accuracy across **25%** and **50%** malicious ratios.
- Demonstrates strong stability and resistance to poisoned gradients even under high attack pressure.

Krum validates its theoretical promise as a defense against Byzantine (adversarial) clients.

***

## Comparative Analysis

### Data Poisoning

| Strategy | Malicious Ratio 0.25 | Malicious Ratio 0.5 |
|-----------|----------------------|----------------------|
| **FedAvg** | Large accuracy drop; unstable training. | Severe collapse of performance. |
| **FedMedian** | Maintains good performance. | Accuracy declines but training remains functional. |
| **Krum** | Matches clean baseline accuracy. | Remains stable with minimal loss increase. |

**Conclusion:**  
Krum is the most reliable against data poisoning, followed by FedMedian. FedAvg suffers greatly even at mild adversarial levels.

***

### Model Poisoning

| Strategy | Malicious Ratio 0.25 | Malicious Ratio 0.5 |
|-----------|----------------------|----------------------|
| **FedAvg** | Accuracy collapses; model becomes unstable. | Near-total loss of learning capability. |
| **FedMedian** | Stable at 0.25, but collapses at 0.5. | Accuracy plummets and fails to converge. |
| **Krum** | Stable and consistent at both levels. | Effectively filters all poisoned updates. |

**Conclusion:**  
Krum offers the strongest resilience to gradient tampering. FedMedian provides partial protection, while FedAvg is the most vulnerable.

***

## Effect of Data Heterogeneity (Dirichlet Alpha) Under Model Poisoning

This experiment studies how the **Dirichlet α parameter**, which controls data distribution heterogeneity, affects model poisoning robustness at a fixed **malicious ratio (25%)**.

| Alpha | Data Distribution | Observations |
|--------|------------------|---------------|
| **0.1** | Highly non-IID | FedAvg unstable; FedMedian performs well; Krum struggles with overly diverse updates. |
| **1** | Moderately non-IID | FedMedian and Krum both strong; FedAvg inconsistent. |
| **10** | Nearly IID | All strategies improve, Krum remains the most stable. |

**Conclusion:**  
Robust aggregators rely on similarity between honest client updates. When data is highly non-IID, Krum can misinterpret natural diversity as adversarial behavior, while FedMedian maintains steadier performance.

***

## Final Insights

- **FedAvg**: Best suited as a baseline; not secure under adversarial settings.
- **FedMedian**: Effective and simple robust defense under moderate threat levels.
- **Krum**: Most reliable and theoretically grounded; performs best in both attack types and across most conditions.

**Trade-off Considerations:**
- Robust strategies may slightly slow convergence or reduce clean-data performance but dramatically improve FL security.

**General Takeaway:**  
Federated systems must adopt robust aggregation strategies like Krum or FedMedian in adversarial or partially trusted environments to maintain reliable model performance.

