# ViT-Tiny Privacy-Preserving Differential Privacy (DP-SGD) Experiment Directory

This directory stores all artifacts, checkpoints, logs, and evaluation benchmarks for the **ViT-Tiny** (`vit_tiny_patch16_224`, `embed_dim=192`, ~5.7M parameters) backbone trained with **Differentially Private Stochastic Gradient Descent (DP-SGD)** across 100 federated communication rounds.

---

## 📁 Directory Structure

```text
experiments/vit_tiny_dp_experiment/
├── checkpoints/
│   ├── flame_round_099.pt             <- Round 99 federated ViT-Tiny DP checkpoint (37.75 MB, tracked)
│   ├── optimal_proto_head_k20.pt      <- 2-layer MLP prototypical head adapted for K=20 (168 KB, tracked)
│   └── flame_round_000.pt..098.pt     <- Intermediate communication rounds (kept local/untracked)
├── logs/
│   ├── training_log_summary.json      <- Compact 100-round per-round losses & privacy audit (33 KB, tracked)
│   └── training_log.json              <- Full raw Kaggle logs (580 MB, local/untracked)
├── results/
│   ├── results.md                     <- Detailed K-shot scaling and comparative analysis report
│   ├── dp_kshot_scaling_results.json  <- Machine-readable few-shot evaluation metrics
│   └── dp_vs_nondp_comparison.json    <- Comparative JSON metrics: With DP vs Without DP
└── README.md                          <- This comprehensive user & reproduction guide
```

---

## 🔬 Model & Privacy Specifications

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Backbone Architecture** | `vit_tiny` | Vision Transformer Tiny (192-dim, 12 layers, 3 attention heads, ~5.7M params) |
| **Self-Supervised Objective** | Masked Autoencoder (MAE) | 80% patch masking ratio reconstructing thoracic anatomical features |
| **Federated Simulation** | 10 Hospital Silos | Dirichlet non-IID statistical partition ($\alpha = 1.0$) |
| **Communication Rounds** | 100 Rounds | 1 local epoch per round per client (AdamW, $lr=0.001$, $wd=0.05$) |
| **Differential Privacy** | DP-SGD Enabled | Sample-level gradient protection via `src/client/dp_engine.py` |
| **Per-Sample Clipping ($C$)** | `1.0` | $L_2$ gradient norm clipping threshold |
| **Noise Multiplier ($\sigma$)** | `1.1` | Gaussian perturbation noise scale $\mathcal{N}(0, \sigma^2 C^2 \mathbf{I})$ |
| **Target Delta ($\delta$)** | `10^-5` | Privacy failure probability bound |
| **Privacy Accountant** | Rényi DP (RDP) | Cumulative composition tracking across micro-batches and rounds |
| **Server Aggregation** | `fedavg` | Strictly FedAvg (avoids AdamW adaptive moment distortion on proximal terms) |
| **Stage 2 Adaptation** | 2-Layer MLP Head | $192 \to 128 \to 128$ with GELU, LayerNorm, and residual skip connection |
| **Metric Formulation** | Cosine Similarity ($\tau = 10.0$) | Hyperspherical metric projection pulling apart class centroids |

---

## 🚀 How to Install and Run Everything

### 1. Environment Setup

Clone the repository and install core dependencies in Python 3.10+:

```bash
git clone https://github.com/nmit-1NT23CS111/Fed-SSL-TB.git
cd Fed-SSL-TB
pip install -r requirements.txt
```

For NVIDIA GPU acceleration (e.g., RTX 2050 / RTX 3060 / A100):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Stage 1: Running Federated Pre-training (With DP)

To launch the 100-round DP-SGD federated training on Kaggle Dual T4 GPUs:

```bash
python -u src/federated/simulation.py \
  --config configs/kaggle_dp_vit_tiny_100round.yaml \
  --parallel
```

To run a fast local test (1 round, synthetic data):
```bash
python src/federated/simulation.py \
  --config configs/kaggle_dp_vit_tiny_100round.yaml \
  --dry-run \
  --federated.rounds=1
```

---

## 🎯 How to Perform Stage 2 Prototypical Head Training & Metric Calculation

Stage 2 adapts a lightweight prototypical projection head on top of the frozen federated encoder using few-shot reference scans ($K$ Normal, $K$ TB).

### Method A: Full Multi-Shot Scaling & Bagging Ensemble (Recommended)

Run the automated evaluation suite across support sizes $K \in \{3, 5, 10, 15, 20, 30\}$ with 5-Head Bagging:

```bash
python scripts/evaluate_final_head_kshot.py \
  --checkpoint experiments/vit_tiny_dp_experiment/checkpoints/flame_round_099.pt \
  --save-head
```

**What this command does automatically:**
1. Loads the frozen ViT-Tiny encoder from `flame_round_099.pt`.
2. Passes Shenzhen ($N=662$) and Montgomery ($N=138$) images through the encoder and caches their 192-dim latent representations.
3. For each $K \in \{3, 5, 10, 15, 20, 30\}$:
   - Evaluates Single Head performance (Seed 42) across 50 epochs of Leave-One-Out (LOO) training.
   - Evaluates 5 independent heads across 5 random support seeds (42, 101, 202, 303, 404).
   - Evaluates the **5-Head Multi-Support Bagging Ensemble** on disjoint test sets.
4. Saves the optimal $K=20$ head weights to `experiments/models/optimal_proto_head_k20.pt` and `experiments/vit_tiny_dp_experiment/checkpoints/optimal_proto_head_k20.pt`.
5. Updates JSON and Markdown reports in `experiments/vit_tiny_dp_experiment/results/`.

### Method B: Single-Run Adaptation via CLI

To evaluate a single configuration using `run_finetune.py`:

```bash
python run_finetune.py \
  --config configs/default.yaml \
  --checkpoint experiments/vit_tiny_dp_experiment/checkpoints/flame_round_099.pt
```

---

## 📊 Summary of Verified Empirical Results

### With DP vs. Without DP (Non-DP Baseline) Comparison

| Configuration / Metric | Without DP (Peak Non-DP) | With DP ($C=1.0, \sigma=1.1$) | Privacy Trade-off |
| :--- | :---: | :---: | :---: |
| **Shenzhen ROC-AUC (K=20, Single Head)** | 82.81% | **81.78%** | **-1.03%** |
| **Shenzhen Accuracy (K=20, Single Head)** | 77.01% | **77.49%** | **+0.48%** |
| **Shenzhen Specificity (K=20, Single Head)** | 77.78% | **81.70%** | **+3.92%** |
| **Shenzhen Sensitivity (K=20, Single Head)** | 76.27% | **73.42%** | **-2.85%** |
| **Shenzhen ROC-AUC (K=20, 5-Head Ensemble)** | **84.97%** | **80.84%** | **-4.13%** |
| **Peak Ensemble ROC-AUC (Across K)** | **86.14%** *(K=15)* | **82.40%** *(K=15)* | **-3.74%** |
| **Montgomery OOD ROC-AUC (K=20 Ensemble)** | 55.02% | **57.07%** | **+2.05%** |
| **Generic Supervised ImageNet ViT-Tiny** | 76.76% | **81.78% / 80.84%** | **+4.08% to +5.02%** |

---

## 🌐 Serving Inferences Live

The adapted $K=20$ prototypical head and ViT-Tiny encoder can be served locally:

```bash
# Start FastAPI backend
python src/web/api.py
```
Test radiograph prediction endpoint:
```bash
curl -X POST "http://localhost:8000/predict" -F "file=@data/raw/Shenzhen/images/images/CHNCXR_0001_0.png"
```
Or view live on the web dashboard: [FedSSL | TB Detection Dashboard](https://fed-ssl-tb-f5vbq8zga-gowda-labs.vercel.app/).
