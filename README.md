# 🧭 GRASP: LLM-Guided Semantic Graph Decomposition with Adaptive Operator Allocation for Large-Scale Spatio-Temporal Forecasting

This repository provides the official implementation of **GRASP** (**G**raph **R**outing with **A**daptive **S**emantic **P**artitioning), a semantic-regime-aware framework for scalable spatio-temporal forecasting. GRASP uses Large Language Models **not as predictors but as semantic graph compilers**: it encodes structured node descriptions with a *frozen* LLM, decomposes a city-scale graph into semantically coherent regimes, and assembles a per-regime recipe of complementary spatial and temporal operators — improving accuracy while reducing inference cost.

---

## 🎯 Why GRASP?

Large-scale spatio-temporal forecasting is usually modeled with a **single architecture over the entire graph**, yet real systems contain heterogeneous semantic regimes whose dynamics favor different inductive biases.

❌ **Architecture–regime mismatch**: No single model dominates all functional regions. On LargeST-GBA and KnowAir, STID leads on urban cores, GWNet on suburban/rural segments, and D²STGNN on basin-stagnant cities — the best model *changes with the semantic regime*.

❌ **Scalability wall**: The $O(N^2)$ cost of adjacency operations makes most graph models infeasible once graphs grow from hundreds to citywide scales ($N \gg 10^3$).

❌ **Semantic heterogeneity**: Physical proximity does not imply pattern similarity — a residential zone and a business district can behave very differently despite being neighbors.

✅ **GRASP's answer**: adapt at the granularity of the **operator**, not the whole model. Decompose the graph into semantic regimes, then compose one spatial + one temporal operator per regime with sparse, top-1 execution.

---

## 🧠 Framework Overview

![GRASP Framework](figs/GRASP.png)

GRASP has an **offline preprocessing** stage and a **joint training / inference** stage:

- **Domain Semantic Skills (DSS)** — pluggable per-domain templates convert node attributes (road class & POI density for traffic; land-use & service zoning for energy; terrain & industry type for meteorology; coverage & user density for mobile) into structured natural-language descriptions, encoded once by a frozen LLM into cached semantic embeddings $\tilde{h}^{sem}_i$.

- **Semantic Graph Decomposition (SGD)** — partitions the graph into $K$ regimes that are *semantically coherent* ($\mathcal{L}_{sem}$), *size-aware* ($\mathcal{L}_{bal}$), and *topology-aware* ($\mathcal{L}_{cut}$), with an LLM-inferred partition count and semantic-anchor warm start.

- **Adaptive Operator Allocation (AOA)** — for each regime, selects one **spatial** operator (diffusion / hypergraph / adaptive-graph / spatial-attention) and one **temporal** operator (linear / temporal-attention / WaveNet) from a heterogeneous library, guided by LLM priors, calibrated by empirical signals, and specialized via FiLM conditioning (SCOS).

- **Sparse recipe execution** — at inference each subgraph runs only its top-1 spatial-temporal recipe; per-subgraph forecasts are scattered back to global node indices.

---

## 📁 Repository Structure

```text
GRASP/
├── main.py                # Entry point (train / eval / ablation)
├── run_all_datasets.sh    # Batch training over all datasets / domains
├── configs/               # Per-dataset YAML configs (inherit base.yaml)
│   ├── base.yaml          # Shared defaults for all datasets
│   ├── ca.yaml  sd.yaml  gba.yaml  gla.yaml  pems03/04/07/08.yaml   # Traffic
│   ├── electricity.yaml  urbanev.yaml                               # Energy
│   ├── knowair.yaml  cityairq.yaml                                  # Meteorology
│   └── shanghai.yaml                                                # Mobile
├── models/
│   ├── dss/               # Domain Semantic Skills (per-domain templates)
│   ├── stage1_sgd/        # Semantic Graph Decomposition
│   ├── stage2_smr/        # Adaptive Operator Allocation (router + spatial/temporal operators)
│   └── stage3_bpa/        # Boundary-aware refinement (optional extension)
├── preprocessing/         # Data loading, adjacency, node semantics & frozen-LLM encoding
├── training/              # 4-phase training orchestration + losses
├── evaluation/            # MAE / RMSE / MAPE metrics + ablation runner
├── utils/                 # Logging utilities
└── datasets/
    ├── generate_data_for_training.py   # Train/val/test split generation
    └── semantic_cache/         # ✅ Provided node semantic descriptions (LLM-step input)
```

> **Note:** For easy reproduction, we provide the **complete set of structured node semantic descriptions** for every dataset under `datasets/semantic_cache/` (`*_semantics_text.json` and `*_semantics.npz`) — the full input to GRASP's LLM semantic step. Running Phase 0 encodes them into the frozen-LLM embeddings and caches everything locally, so you can reproduce the whole pipeline end-to-end out of the box (and freely swap in a different LLM encoder if you wish).

---

## ⚙️ Installation

```bash
# Python >= 3.8, PyTorch >= 2.0 with CUDA
pip install torch numpy scipy pandas pyyaml h5py
# Optional — only needed to (re)generate semantics locally:
pip install transformers accelerate   # local LLM via vLLM/HF
```

### Requirements

- Python ≥ 3.8, PyTorch ≥ 2.0
- numpy, scipy, pandas, pyyaml, h5py
- *(optional, for regenerating semantics)* `transformers`, `accelerate`, or access to an OpenAI-compatible API

---

## 📦 Datasets

GRASP is evaluated on **10 datasets across 4 domains**. Configs for additional PeMS splits (03/04/08) are also included.

| Domain | Dataset | Source |
| --- | --- | --- |
| **Traffic** | SD, GBA, GLA, CA | [LargeST](https://github.com/liuxu77/LargeST) · [Kaggle mirror](https://www.kaggle.com/datasets/liuxu77/largest) |
| **Traffic** | PeMS03 / 04 / 07 / 08 | [BasicTS](https://github.com/GestaltCogTeam/BasicTS) |
| **Energy** | Electricity | [TFB](https://github.com/decisionintelligence/TFB) |
| **Energy** | UrbanEV | [ST-EVCDP](https://github.com/IntelligentSystemsLab/ST-EVCDP) |
| **Meteorology** | KnowAir | [PM2.5-GNN](https://github.com/shuowang-ai/PM2.5-GNN) |
| **Meteorology** | China City Air Quality | [GAGNN](https://github.com/Friger/GAGNN) |
| **Mobile** | Shanghai Mobile | [Google Drive](https://drive.google.com/file/d/1TWD3QDBrsn90zxbDom94BF4fR-NOp0Pi/view) |

### Data preparation

1. Download the raw data for the datasets you need and place them under `data/<dataset>/`.
2. For **LargeST** subsets (SD / GBA / GLA / CA), follow the LargeST preprocessing notebooks to produce cleaned flow files, then generate train/val/test splits:

   ```bash
   python datasets/generate_data_for_training.py --dataset sd --years 2019
   ```

   This writes `data/<dataset>/<years>/his.npz` and `idx_{train,val,test}.npy` following the LargeST / AGCRN layout:

   ```text
   data/<dataset>/<adj>.npy
   data/<dataset>/<years>/his.npz
   data/<dataset>/<years>/idx_{train,val,test}.npy
   ```

3. **Node semantic descriptions** (the input to the offline LLM step) are provided in `datasets/semantic_cache/`. Point the loader to them by setting `data.semantic_cache_dir: datasets/semantic_cache/` in your config (or copy the folder to the default `data/semantic_cache/`).
4. **Run the offline LLM encoding** (Phase 0). Configure the LLM backend in the config's `sgd` section — a local model via `llm_model_path` (`llm_backend: vllm`), or an OpenAI-compatible API (`llm_backend: openai | deepseek` with `llm_api_key` / `llm_api_base`) — then run:

   ```bash
   python main.py --config configs/ca.yaml --phase 0 --device cuda
   ```

   This encodes the provided descriptions into `*_llm_embed.npy` (plus semantic-type and operator embeddings) and caches them back into `datasets/semantic_cache/`. Subsequent runs reuse the cache. To build descriptions for a **new** dataset from raw data, the extractor (`preprocessing/semantic_extractor.py`) generates them from `his.npz` via the domain's DSS template.

---

## 🚀 Quick Start

GRASP trains in four phases orchestrated by `training/trainer.py`:

| Phase | Stage | What it does |
| :---: | --- | --- |
| **0** | SGD | Frozen-LLM semantics → semantic graph decomposition into $K$ subgraphs |
| **1** | Calibration | Calibrate LLM operator priors with empirical validation signals |
| **2** | Joint training | Factorized soft allocation + operator training (masked-MAE) |
| **3** | Refinement | Optional boundary-aware fine-tuning (engineering extension) |

### Train a single dataset

```bash
# Full 4-phase pipeline
python main.py --config configs/ca.yaml --phase all --device cuda

# Run a single phase
python main.py --config configs/ca.yaml --phase 1 --device cuda
```

### Evaluate

```bash
# Evaluate a checkpoint
python main.py --config configs/ca.yaml --mode eval --ckpt <checkpoint.pt> --device cuda
```

### Batch training over all datasets

```bash
# All datasets
bash run_all_datasets.sh

# Specific datasets
bash run_all_datasets.sh sd gba gla ca

# One domain only  (traffic / energy / meteorology / mobile)
DOMAIN=traffic bash run_all_datasets.sh

# Skip datasets that already have checkpoints; print commands without running
RESUME=1 bash run_all_datasets.sh
DRY_RUN=1 bash run_all_datasets.sh
```

Environment variables: `PYTHON`, `DEVICE` (default `cuda`), `PHASE` (`0/1/2/3/all`), `RESUME`, `DRY_RUN`, `MAX_HOURS`, `DOMAIN`.

---

## 🔧 Configuration

Each dataset config inherits from `configs/base.yaml` and overrides only what differs. Key sections:

- **`data`** — domain (drives DSS selection), dataset key, sequence length / horizon, channels, batch size, adjacency processing.
- **`sgd`** — LLM backend (`vllm` local · `openai` · `deepseek`), semantic embedding dim, partition count `K`, and the multi-constraint clustering weights (`lambda_bal`, `lambda_cut`, ...).
- **`experts` / `router`** — operator library dimensions and the compositional allocation network (calibration, diversity regularization, hard top-1 inference).
- **`bpa`**, **`adaptation`**, **`training`** — optional refinement, online adaptation, and training hyperparameters.

**LLM backend** is only needed to *regenerate* semantics. The cached embeddings under `datasets/semantic_cache/` let you train and evaluate with no LLM and an empty `llm_api_key`.

---

## 🙏 Acknowledgments

We thank the authors of the datasets and reference implementations used in this work, including [LargeST](https://github.com/liuxu77/LargeST), [BasicTS](https://github.com/GestaltCogTeam/BasicTS), [TFB](https://github.com/decisionintelligence/TFB), [PM2.5-GNN](https://github.com/shuowang-ai/PM2.5-GNN), [ST-EVCDP](https://github.com/IntelligentSystemsLab/ST-EVCDP), and the broader spatio-temporal forecasting community.
