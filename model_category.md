**Model Category: TinyML/Edge-Suitable**

| Category     | Parameter              | Symbol    | Value / Setting          |
|--------------|------------------------|-----------|--------------------------|
| Architectural| Hidden Dimension      | $d_h$    | 64                      |
|              | Window Size (Time)    | $m$      | 10                      |
|              | Feature Count         | $n$      | 3 (from sample data)    |
|              | Text Embedding Dim    | $d_{emb}$| N/A (numerical timeseries)|
|              | Nonlinear (RFF) Mapping Dimension | $d_{rff}$ | N/A (no RFF used) |
|              | Kernel Type           | -        | None (Neural Attention) |
| Training Pipeline | Optimizer         | -        | Adam                    |
|              | Learning Rate         | $\eta$   | 0.001                   |
|              | Gradient Accumulation | $K$      | 1 (implicit)            |
|              | Batch Size            | $B$      | 32                      |

**Rationale:** ~34k params, low seq len → efficient for edge devices (e.g., MCU inference). Fits TinyML criteria (<1MB weights, fast inference).
