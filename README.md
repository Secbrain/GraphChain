# GraphChain: Fine-Grained Slice-Chaining for Dynamic Graph Classification

**GraphChain** is a fine-grained, causality-preserving framework for dynamic graph classification. Unlike traditional event-stream or snapshot-based DGNNs, GraphChain represents temporal evolution as a sequence of **micro-slices**, temporally consistent, order-preserving subgraphs, enabling localized reasoning while preserving global causal coherence.

We introduce: (i) A **causal intra-slice encoder** for temporally ordered message passing. (ii) A **causal inter-slice reader** (GRU or attention-based) for long-range temporal dependencies. (iii) A **dual-timescale gating mechanism** that balances transient bursts and persistent context. (iv) Auxiliary losses, **slice-chain consistency** and **temporal contrastive loss (TCL)** — aligning local and global decisions. (v) A lightweight **prototype memory** enabling class-incremental learning.

## Requirements

```bash
pip install torch 
pip install numpy 
pip install scikit-learn 
pip install networkx 
pip install matplotlib
pip install seaborn tqdm
```

## GraphChain Overview

<p align="center">
  <img src="./fig/overview.png" alt="GraphChain architecture overview" width="70%">
</p>
<p align="center"><b>Figure:</b> Architecture of the GraphChain framework.</p>

GraphChain decomposes a dynamic graph into **micro-slices**, each capturing short-lived but decisive structural variations.  
Each slice is processed by a causal GNN encoder, producing slice embeddings that form a **slice chain**.  
A causal sequence model (GRU or causal attention) reads the chain to produce the final graph-level prediction.


## Core Components

<p align="center">
  <img src="./fig/arch.png" alt="The system architecture of GraphChain" width="70%">
</p>
<p align="center"><b>Figure:</b> The system architecture of GraphChain.</p>

### 1. Micro-Slice Construction
Slices can be generated using:
- **Fixed-time slicing:** partition by a fixed temporal span ∆t.  
- **Fixed-count slicing:** cut after every *m* events.  
- **Adaptive slicing:** trigger new slices when a change magnitude exceeds a threshold θ (e.g., kernel MMD or feature drift).

### 2. Causal Intra-Slice Encoder
Encodes events within each slice in non-decreasing timestamp order:

```python
h_v = GRU(update(msg_u, msg_v), h_v_prev)
```

This ensures strict causal message passing and preserves event order fidelity.

### 3. Inter-Slice Chain Reader
Two interchangeable options:
- **GRU Reader:** efficient sequential state propagation.
- **Causal Attention Reader:** transformer-style attention with causal masking for long-range dependencies.

### 4. Dual-Timescale Gate
Balances short-term bursts and long-term trends:

```python
g_k = σ(Wg[h_k || l_{k-1}])
l_k = g_k * l_{k-1} + (1 - g_k) * tanh(Wl[h_k])
```

### 5. Learning Objectives
The overall training objective combines three terms:

$$
\mathcal{L} = \mathcal{L}_{CE} + λ_{cons} \mathcal{L}_{cons} + λ_{tcl} \mathcal{L}_{TCL}
$$

- **Cross-Entropy Loss (CE):** standard graph-level supervision.  
- **Consistency Loss (Lcons):** enforces agreement between local slice votes and the final prediction.  
- **Temporal Contrastive Loss (LTCL):** sharpens change localization between adjacent slices.


## Example Usage

```python
from graphchain import GraphChainModel, build_slices, train_epoch

# 1. Construct micro-slices from a dynamic graph event stream
slices = build_slices(events, method='adaptive', max_events=64)

# 2. Initialize GraphChain
model = GraphChainModel(
    in_dim=128, hidden_dim=256, 
    reader='gru', num_classes=2
)

# 3. Train the model
for epoch in range(50):
    loss = train_epoch(model, train_data, optimizer)
    print(f"Epoch {epoch}: loss={loss:.4f}")
```


## Evaluation

GraphChain is evaluated on five dynamic graph benchmarks, **Forum-java**, **HDFS**, **Gowalla**, **FourSquare**, and **Brightkite**. and compared against 13 baselines, including TGAT, TGN, and TP-GNN.

| Dataset | GraphChain (Attn) | TP-GNN | Improvement |
|----------|------------------:|-------:|-------------:|
| Forum-java | **99.57%** | 99.26% | +0.31 |
| HDFS       | **99.04%** | 98.35% | +0.69 |
| Gowalla    | **99.13%** | 98.25% | +0.88 |
| FourSquare | **99.82%** | 99.55% | +0.27 |
| Brightkite | **97.73%** | 96.60% | +1.13 |

GraphChain achieves **state-of-the-art F1 scores** across all datasets, with low per-slice latency (<1 ms) and 10–15% smaller memory footprint than TP-GNN.

## Visualization

<p align="center">
  <img src="./fig/slice_visualization.png" alt="Adaptive slicing on event streams" width="70%">
</p>
<p align="center"><b>Figure:</b> Adaptive slicing automatically aligns micro-slices with bursty structural changes.</p>

## References

- [TP-GNN: Continuous Dynamic Graph Neural Network for Graph Classification](https://ieeexplore.ieee.org/abstract/document/10598033/)  
- [Inductive Representation Learning on Temporal Graphs](https://arxiv.org/abs/2002.07962)

