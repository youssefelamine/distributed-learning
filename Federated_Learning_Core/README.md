# Federated Learning on FashionMNIST: Experimental Report

##  Overview

This project explores the use of **Federated Learning (FL)** with the **FashionMNIST** dataset using the Flower (Flwr) framework. The main objective was to investigate the effects of various hyperparameters on the performance of a federated model across multiple clients. 

Federated Learning enables multiple devices (clients) to collaboratively train a shared model without exposing their local data, preserving privacy while leveraging distributed computation. In our setup, training is simulated across virtual clients using PyTorch.

---

## 🛠️ Experimental Pipeline Overview 

To provide a clear understanding of the workflow behind the experiments, here is a step-by-step summary of the key components and scripts involved in the federated learning system, with detailed explanations of their roles and example usage.

---

### Step 1: Data Generation and Loading  
- **File:** `generatedata.py`  
- **Functionality:**  
  This script is responsible for preparing the dataset for federated learning. It loads the FashionMNIST dataset, partitions it and saves each client's data as a PyTorch `Subset` object in the `clients/` directory. This ensures each client receives a unique, non-overlapping subset of the data, simulating real-world federated scenarios.



### Step 2: Model Definition  
- **File:** `model.py`  
- **Functionality:**  
  This file defines the PyTorch model architecture used by all clients. The main class, `CustomFashionModel`, is a convolutional neural network (CNN) tailored for FashionMNIST. It includes two convolutional layers, two fully connected layers, and implements methods for training (`train_epoch`), evaluation (`test_epoch`), and parameter exchange (`get_model_parameters`, `set_model_parameters`). These methods are essential for federated learning, enabling the server to aggregate model updates from different clients.


### Step 3: Client Logic  
- **File:** `client2.py`  
- **Functionality:**  
  This file implements the federated client using Flower's `NumPyClient` interface and PyTorch. Each client:
    - Loads its partitioned data from the `clients/` directory.
    - Instantiates the `CustomFashionModel` from `model.py`.
    - Implements methods for parameter exchange (`get_parameters`, `set_parameters`), local training (`fit`), and evaluation (`evaluate`), all using PyTorch.
    - Handles device selection (CPU/GPU) and uses PyTorch's DataLoader for batching.
    - Communicates with the server to participate in federated training rounds.
- **Example usage:**  
  The client logic is invoked by the runner script in Step 4.

---

### Step 4: Running a Client  
- **File:** `run_client2.py`  
- **Functionality:**  
  This script launches a federated client process. It:
    - Parses command-line arguments for client ID and server address.
    - Instantiates the client using `create_client` from `client2.py`.
    - Connects to the Flower server and starts the federated learning loop, enabling the client to participate in training and evaluation rounds.
- **Example usage:**  
  ```bash
  python run_client2.py 0 
  ```
  This starts client 0 and connects it to the server. The command will fail if the server is not running.

---

### Step 5: Client Manager and Aggregation Strategy  
- **Files:** `client_manager2.py`, `server2.py`, `strategy.py`  
- **Functionality:**  
  - `client_manager2.py` implements an enhanced client manager that tracks client connections, waits for a minimum number of clients, and provides statistics about connected clients. This ensures robust coordination and monitoring of client participation.
  - **Aggregation strategies** (such as FedAvg or custom strategies) can be defined in two ways:
    - **Imported from `strategy.py`:** You can implement your strategy in a separate file (`strategy.py`) and import it into the server script for modularity and reuse.
    - **Defined directly in `server2.py`:** You can also define the aggregation strategy class directly within the server script itself.
  - In this project, although the `strategy.py` file is set up and available for defining strategies, but since we are only going to use the aggregation strategy (`FedAvg`), it was defined directly inside the `server2.py` file for clarity and direct control.
  - The server uses these components to select clients for each round and aggregate their model updates, directly impacting the global model's convergence and performance.

### Step 6: Running the Server  
- **File:** `server2.py`  
- **Functionality:**  
  This script orchestrates the federated learning process. It:
    - Loads configuration from `config.json` (number of rounds, server address, etc.).
    - Instantiates the client manager and aggregation strategy.
    - Starts the Flower server, which listens for client connections and manages the training rounds.
    - After training, saves metrics such as distributed loss, centralized loss, and accuracy to a timestamped JSON file for later analysis and visualization.
- **Example usage:**  
  ```bash
  python server2.py
  ```
  This starts the federated learning server using the configuration in `config.json`.

---

##  Step 7: Experimentation

All experiments were conducted using the following base configuration unless stated otherwise:

- **Default Parameters**:
  - Number of clients: 10
  - Rounds: 30
  - Epochs per round: 1
  - Batch size: 32
  - Learning rate: 0.01
  - Alpha Dirichlet: 1.2 (for data heterogeneity)

Metrics recorded per round:
- **Distributed Loss**: Averaged loss across all clients before aggregation
- **Centralized Loss**: Loss evaluated on a central test set after model aggregation
- **Accuracy**: Evaluation of the global model accuracy per round

We conducted **five experiments** to assess the impact of key federated learning parameters.

---

##  Experiment 1: Varying Number of Clients (2 vs 10)

> **Parameters**:  
> 30 Rounds | 1 Epoch | Batch Size: 32 | Learning Rate: 0.01 | Alpha Dirichlet: 1.2

This experiment evaluates the impact of scaling the number of clients from 2 to 10 while keeping all other settings constant.

### 🔹 1. Distributed Loss over Rounds
![Distributed Loss](figures/distributed_loss_comparison_10_clients_vs_2_clients.png)

### 🔹 2. Centralized Loss over Rounds
![Centralized Loss](figures/centralized_loss_comparison_10_clients_vs_2_clients.png)

### 🔹 3. Accuracy (Distributed Fit) over Rounds
![Accuracy](figures/accuracy_comparison_10_clients_vs_2_clients.png)


##  Experiment 2: Number of Rounds (10 vs 30 Rounds)

> **Parameters**:  
> 2 Clients | 1 Epoch | Batch Size: 32 | Learning Rate: 0.01 | Alpha Dirichlet: 1.2

Here, we analyze how the number of global training rounds influences learning effectiveness.

### 🔹 1. Distributed Loss over Rounds
![Distributed Loss](figures/distributed_loss_comparison_10_rounds_vs_30_rounds__20250525-223222.png)

**Analysis**:  
30 rounds show a significant reduction in loss, continuing to improve where the 10-round version plateaus early.

### 🔹 2. Centralized Loss over Rounds
![Centralized Loss](figures/centralized_loss_comparison_10_rounds_vs_30_rounds__20250525-223222.png)

**Analysis**:  
The centralized model benefits from prolonged training. More communication rounds lead to better global coordination and performance.

### 🔹 3. Accuracy (Distributed Fit) over Rounds
![Accuracy](figures/accuracy_comparison_10_rounds_vs_30_rounds__20250525-223222.png)

**Conclusion**:  
30 rounds clearly outperform 10, showing better convergence and higher accuracy. We adopt 30 rounds as moving forward.

---

##  Experiment 3: Epochs per Round (1 vs 3 Epochs)

> **Parameters**:  
> 2 Clients | 30 Rounds | Batch Size: 32 | Learning Rate: 0.01 | Alpha Dirichlet: 1.2

This experiment tests whether increasing local computation improves global performance.

### 🔹 1. Distributed Loss over Rounds
![Distributed Loss](figures/distributed_loss_comparison_1_epoch_vs_3_epochs_20250525-224930.png)

### 🔹 2. Centralized Loss over Rounds
![Centralized Loss](figures/centralized_loss_comparison_1_epoch_vs_3_epochs_20250525-224930.png)

### 🔹 3. Accuracy (Distributed Fit) over Rounds
![Accuracy](figures/accuracy_comparison_1_epoch_vs_3_epochs_20250525-224930.png)


##  Experiment 4: Data Heterogeneity (Dirichlet α = 1.2 vs 0.5)

> **Parameters**:  
> 2 Clients | 30 Rounds | 1 Epoch | Batch Size: 32 | Learning Rate: 0.01

The Dirichlet α parameter controls how IID (independent and identically distributed) the data is across clients.

### 🔹 1. Distributed Loss over Rounds
![Distributed Loss](figures/distributed_loss_comparison_alpha_:_0.5_vs_alpha_:_1.2__20250525-225805.png)

### 🔹 2. Centralized Loss over Rounds
![Centralized Loss](figures/centralized_loss_comparison_alpha_:_0.5_vs_alpha_:_1.2__20250525-225805.png)

### 🔹 3. Accuracy (Distributed Fit) over Rounds
![Accuracy](figures/accuracy_comparison_alpha_:_0.5_vs_alpha_:_1.2__20250525-225805.png)

**Analysis**:  
The α = 1.2 setting results in better loss and accuracy, suggesting a more balanced data distribution helps stabilize training and improve generalization.

---

##  Experiment 5: Batch Size & Learning Rate

> **Parameters**:  
> - **Model A**: Batch Size 32 | Learning Rate 0.01  
> - **Model B**: Batch Size 64 | Learning Rate 0.1  
> Other Parameters: 2 Clients | 30 Rounds | 1 Epoch | α = 1.2

This test checks the impact of changing both batch size and learning rate together.

### 🔹 1. Distributed Loss over Rounds
![Distributed Loss](figures/distributed_loss_comparison_Batch-size:_32_and_Learning-rate:_0.01_vs_Batch-size:_64_and_Learning_rate:_0.1_20250525-230629.png)

### 🔹 2. Centralized Loss over Rounds
![Centralized Loss](figures/centralized_loss_comparison_Batch-size:_32_and_Learning-rate:_0.01_vs_Batch-size:_64_and_Learning_rate:_0.1_20250525-230629.png)

### 🔹 3. Accuracy (Distributed Fit) over Rounds
![Accuracy](figures/accuracy_comparison_Batch-size:_32_and_Learning-rate:_0.01_vs_Batch-size:_64_and_Learning_rate:_0.1_20250525-230629.png)


##  Appendix

- Scripts used:
  - `analyze_results.py`: For single-run visualizations.
  - `compare.py`: For pairwise result comparisons and plotting.
- All figures are stored in the `figures/` directory and generated dynamically with timestamps.