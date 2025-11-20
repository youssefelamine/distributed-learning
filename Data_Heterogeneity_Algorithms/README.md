# Federated Learning: Data Heterogeneity Algorithms

A comprehensive implementation of federated learning algorithms designed to handle data heterogeneity in distributed machine learning scenarios. This project evaluates three state-of-the-art federated learning strategies on Fashion-MNIST classification tasks.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Algorithms Implemented](#algorithms-implemented)
- [Dependencies](#idependencies)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results & Analysis](#results--analysis)
- [Technical Details](#technical-details)

## 🎯 Overview

Federated Learning (FL) enables collaborative model training across multiple clients while maintaining data privacy. However, **data heterogeneity** (non-IID data distributions) across clients poses significant challenges, including:

- **Client drift**: Local models diverge from the global model
- **Slower convergence**: Heterogeneous data slows down training
- **Reduced accuracy**: Model performance degrades with non-IID data

This project implements and compares three federated learning strategies specifically designed to address these challenges:

1. **FedAvg** - Standard federated averaging baseline
2. **FedProx** - Proximal regularization to reduce client drift
3. **SCAFFOLD** - Variance reduction using control variates

## ✨ Features

- **Multiple FL Algorithms**: FedAvg, FedProx, and SCAFFOLD implementations
- **Data Heterogeneity Simulation**: Dirichlet distribution-based non-IID data partitioning
- **Comprehensive Metrics**: Track loss, accuracy, and convergence across rounds
- **Visualization Tools**: Generate comparative plots and analysis reports
- **Configurable Architecture**: JSON-based configuration for easy experimentation
- **Production-Ready Code**: Clean, documented, and well-structured codebase

## 🧠 Algorithms Implemented

### FedAvg (Federated Averaging)

The foundational federated learning algorithm that aggregates client model updates using weighted averaging.

**Key Characteristics:**
- Simple weighted averaging of client models
- Baseline for comparing other algorithms
- Works well with IID data but struggles with heterogeneity

### FedProx (Federated Proximal)

Extends FedAvg by adding a proximal term to the local objective function to limit client drift.

**Key Characteristics:**
- Adds regularization term: `(μ/2) * ||w - w_global||²`
- Reduces client drift in heterogeneous settings
- Configurable proximal coefficient (μ)

### SCAFFOLD (Stochastic Controlled Averaging)

Uses control variates to reduce variance in client updates and accelerate convergence.

**Key Characteristics:**
- Maintains client and server control variates
- Corrects for client drift using variance reduction
- Better convergence in highly non-IID scenarios


### Dependencies

- `torch==2.7.0` - Deep learning framework
- `torchvision==0.22.0` - Computer vision datasets and models
- `flwr==1.18.0` - Flower federated learning framework
- `numpy==2.0.2` - Numerical computing
- `pandas==2.2.3` - Data manipulation
- `matplotlib==3.9.4` - Visualization
- `scikit-learn==1.6.1` - Machine learning utilities
- `tqdm==4.67.1` - Progress bars
- `prettytable==3.16.0` - Formatted tables

## 📁 Project Structure

```
Data_Heterogeneity_Algorithms/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── config.json                  # Configuration file
├── .gitignore                   # Git ignore patterns
│
├── model.py                     # CNN model architecture
├── generatedata.py              # Non-IID data generation
│
├── server.py                    # FedAvg/FedProx server
├── strategies.py                # FL strategy implementations
├── fedavgclient.py             # FedAvg client
├── fedproxclient.py            # FedProx client
├── run_fedavgclient.py         # FedAvg client launcher
├── run_fedproxclient.py        # FedProx client launcher
│
├── scaffoldserver.py           # SCAFFOLD server
├── scaffoldstrat.py            # SCAFFOLD strategy
├── scaffoldclient.py           # SCAFFOLD client
├── scaffoldclient_manager.py   # SCAFFOLD client manager
├── run_scaffoldclient.py       # SCAFFOLD client launcher
│
├── analyze_results.py          # Results visualization
├── analyze1.py                 # Additional analysis tools
│
├── results/                    # Training results (JSON)
├── figures/                    # Generated plots
├── clients/                    # Client data partitions
└── data/                       # FashionMNIST dataset
```

## 🚀 Usage

### Step 1: Generate Non-IID Data

Generate heterogeneous data distributions using Dirichlet distribution:

```bash
python generatedata.py --config config.json
```

**Alpha Parameter:**
- `α = 0.1`: High heterogeneity (highly non-IID)
- `α = 1.0`: Moderate heterogeneity
- `α = 10.0`: Low heterogeneity (closer to IID)

### Step 2: Run Federated Learning

#### Option A: FedAvg

**Terminal 1 - Start Server:**
```bash
python server.py fedavg
```

**Terminal 2-N - Start Clients:**
```bash
python run_fedavgclient.py 0  # Client 0
python run_fedavgclient.py 1  # Client 1
# ... repeat for each client
```

#### Option B: FedProx

**Terminal 1 - Start Server:**
```bash
python server.py fedprox
```

**Terminal 2-N - Start Clients:**
```bash
python run_fedproxclient.py 0  # Client 0
python run_fedproxclient.py 1  # Client 1
# ... repeat for each client
```

#### Option C: SCAFFOLD

**Terminal 1 - Start Server:**
```bash
python scaffoldserver.py
```

**Terminal 2-N - Start Clients:**
```bash
python run_scaffoldclient.py --client_id 0
python run_scaffoldclient.py --client_id 1
# ... repeat for each client
```

### Step 3: Analyze Results

Visualize and compare algorithm performance:

```bash
python analyze_results.py
```

This generates:
- Loss curves (distributed and centralized)
- Accuracy progression plots
- Comparative visualizations across algorithms

## ⚙️ Configuration

Edit `config.json` to customize experiments:

```json
{
  "num_rounds": 5,           // Number of federated rounds
  "num_clients": 2,          // Clients per round
  "min_clients": 2,          // Minimum clients to start
  "total_clients": 10,       // Total clients in pool
  "epochs": 3,               // Local training epochs
  "dataset_name": "FashionMNIST",
  "alpha_dirichlet": 0.1,    // Data heterogeneity (0.1 = high)
  "batch_size": 64,
  "learning_rate": 0.01,
  "server_address": "localhost:8080",
  "strategy": "scaffold",    // fedavg, fedprox, or scaffold
  "data_dir": "clients",
  "results_dir": "results",
  "max_grad_norm": 5.0      // Gradient clipping threshold
}
```

### Key Parameters

| Parameter | Description | Default | Recommended Range |
|-----------|-------------|---------|-------------------|
| `num_rounds` | Training rounds | 5 | 5-50 |
| `num_clients` | Clients per round | 2 | 2-10 |
| `total_clients` | Total client pool | 10 | 5-100 |
| `epochs` | Local epochs | 3 | 1-5 |
| `alpha_dirichlet` | Data heterogeneity | 0.1 | 0.1-10.0 |
| `learning_rate` | Learning rate | 0.01 | 0.001-0.1 |
| `batch_size` | Batch size | 64 | 32-128 |

## 📊 Results & Analysis

The project includes comprehensive analysis tools:

### Metrics Tracked

- **Distributed Loss**: Training loss across clients
- **Centralized Loss**: Evaluation loss on test data
- **Accuracy**: Classification accuracy per round
- **Convergence Speed**: Rounds to reach target accuracy

### Visualization

Run the analysis script to generate:

```bash
python analyze_results.py
```

### Expected Observations

1. **High Heterogeneity (α=0.1):**
   - SCAFFOLD converges fastest
   - FedProx shows improved stability over FedAvg
   - FedAvg may struggle with convergence

2. **Moderate Heterogeneity (α=1.0):**
   - FedProx and SCAFFOLD perform similarly
   - FedAvg shows reasonable performance

3. **Low Heterogeneity (α=10.0):**
   - All algorithms perform comparably
   - FedAvg is sufficient

## 🔧 Technical Details

### Model Architecture

**CustomFashionModel** - CNN for Fashion-MNIST:
- Conv1: 1→32 channels, 3×3 kernel, ReLU, MaxPool(2×2)
- Conv2: 32→64 channels, 3×3 kernel, ReLU, MaxPool(2×2)
- FC1: 3136→128, ReLU
- FC2: 128→10 (output classes)

### Data Partitioning

Non-IID partitioning using Dirichlet distribution:

```python
proportions = np.random.dirichlet(np.repeat(alpha, k))
```

Where:
- `k` = number of clients
- `alpha` = concentration parameter

### Communication Protocol

Uses Flower framework's gRPC protocol:
- Clients connect to `localhost:8080`
- Parameters serialized as numpy arrays
- Metrics transmitted as JSON

