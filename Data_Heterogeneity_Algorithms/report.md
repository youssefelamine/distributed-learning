## . Introduction

Federated Learning (FL) has emerged as a powerful approach for decentralized model training, enabling multiple clients to collaboratively improve a shared model while maintaining data privacy. In this practical session, we aim to **analyze the performance of a fashion classification model** under different FL algorithms and explore the impact of **data heterogeneity**.

Our study focuses on evaluating three FL strategies:
- **FedAvg**, the standard approach for federated optimization.
- **FedProx**, which introduces a proximal regularization term to mitigate client drift.
- **SCAFFOLD**, a variance reduction method using control variates.

A key challenge in FL is **data heterogeneity**, where client data distributions vary significantly. This can lead to **client drift**, causing instability and slower model convergence. To investigate these effects, we simulate training under different **heterogeneity levels**, controlled by the **Dirichlet distribution parameter** \( \alpha \).

By analyzing model accuracy, loss trends, and convergence speed across different algorithms, we aim to determine:
- How **data heterogeneity** influences model training.
- Which algorithm is most effective for handling **non-IID data** in fashion classification tasks.
- The practical trade-offs between **FedAvg, FedProx, and SCAFFOLD** in real-world FL scenarios.

Through systematic experimentation, we will gain deeper insights into **algorithmic strategies** for stabilizing FL training in heterogeneous environments.

