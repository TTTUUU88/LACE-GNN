<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
  <img src="assets/logo-light.png" width="520" alt="LACE-GNN">
</picture>

<h3>When Should Multimodal Graphs Fuse?<br>Layer-Adaptive Cross-Modal Embedding for Multimodal Graph Learning</h3>

**AAAI 2027**

Jiarui Tu<sup>1,2</sup> · Jinpeng Chen<sup>1,2*</sup> · ShaoKun Liu<sup>3</sup> · Qimin Zhou<sup>1</sup> · Zhenye Yang<sup>1,2</sup> · Ruichen Zhou<sup>1,2</sup> · Xiongnan Jin<sup>4</sup>

<sup>1</sup>School of Computer Science (National Pilot Software Engineering School), Beijing University of Posts and Telecommunications<br>
<sup>2</sup>Key Laboratory of Trustworthy Distributed Computing and Service (BUPT), Ministry of Education<br>
<sup>3</sup>The Hong Kong University of Science and Technology (Guangzhou)<br>
<sup>4</sup>School of Artificial Intelligence, Shenzhen University<br>
<sup>*</sup>Corresponding author

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue)](#-citation)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)](#-installation)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

🧩 [Framework](#-framework) · 🚀 [Installation](#-installation) · 📦 [Data](#-data) · ⚡ [Training](#-training-and-evaluation) · 🔍 [Diagnostic](#-support-transition-diagnostic) · 📝 [Citation](#-citation)

</div>

## 🗞 News

- **2026-12-01**: LACE-GNN is accepted to AAAI 2027.
- **2026-12**: Training, evaluation, and diagnostic code is released.

Existing multimodal graph methods fix where cross-modal interaction happens, either before graph propagation or after modality-specific propagation. We find that the modality support of an individual node or edge frequently changes across propagation depths: on Book-NC, only 22.2% of nodes keep the same support state from depth 0 to 4. Our answer to *when* multimodal graphs should fuse is therefore **at every layer, from the current modality states**. LACE-GNN recomputes gated cross-modal fusion at every layer, propagates textual, visual, and fused states in three separate streams, and feeds the propagated fused context back into persistent modality-specific states.

## 🧩 Framework

<p align="center">
  <img src="assets/framework.png" alt="LACE-GNN architecture" width="100%">
</p>

Each LACE layer applies modality projection and gated fusion, three-stream GraphSAGE propagation, and feature transformation. Only the textual and visual states are carried to the next layer; the fused state is recomputed at every layer.

## 💡 Motivation

<p align="center">
  <img src="assets/motivation.png" alt="Propagation-dependent modality support on Book-NC" width="90%">
</p>

(a) Proportions of the four support states (Text-only, Visual-only, Both supported, Both unsupported) across propagation depths on Book-NC. (b) Most nodes change support state at least once.

## 🚀 Installation

Tested with Python 3.10, PyTorch 2.0.1 (CUDA 11.8), and DGL 1.1.2.

```bash
git clone https://github.com/TTTUUU88/LACE-GNN.git
cd LACE-GNN
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
pip install dgl==1.1.2+cu118 -f https://data.dgl.ai/wheels/cu118/repo.html
pip install -r requirements.txt
```

## 📦 Data

We use five benchmarks from [MM-GRAPH](https://github.com/mm-graph-benchmark/mm-graph-benchmark) with their official splits and evaluators. Download them from the [MM-GRAPH Hugging Face repository](https://huggingface.co/datasets/mm-graph-org/mm-graph) into `data/`. For the main experiments, only the CLIP features are needed:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download mm-graph-org/mm-graph --repo-type dataset --local-dir data \
  --include "books-lp/lp-edge-split.pt" "books-lp/node_mapping.pt" "books-lp/clip_feat.pt" \
            "cloth-copurchase/lp-edge-split.pt" "cloth-copurchase/node_mapping.pt" "cloth-copurchase/clip_feat.pt" \
            "sports-copurchase/lp-edge-split.pt" "sports-copurchase/node_mapping.pt" "sports-copurchase/clip_feat.pt" \
            "books-nc/nc_edges-nodeid.pt" "books-nc/labels-w-missing.pt" "books-nc/split.pt" "books-nc/clip_feat.pt" \
            "ele-fashion/nc_edges-nodeid.pt" "ele-fashion/labels-w-missing.pt" "ele-fashion/split.pt" "ele-fashion/clip_feat.pt"
```

| Paper name | Task | `--dataset` |
| --- | --- | --- |
| Book-LP | Link prediction | `books-lp` |
| Amazon-Cloth | Link prediction | `cloth-copurchase` |
| Amazon-Sports | Link prediction | `sports-copurchase` |
| Book-NC | Node classification | `books-nc` |
| Ele-Fashion | Node classification | `ele-fashion` |

Scripts read `data/{dataset}` by default; use `--data_root` to point elsewhere. Each `{feat_name}_feat.pt` stores `[text_feat | visual_feat]`, with `feat_name` in `clip`, `imagebind`, `t5dino`, `t5vit` (selected by `--feat_name`; all main results use `clip`).

```text
data/{lp_dataset}/                 data/{nc_dataset}/
├── lp-edge-split.pt               ├── nc_edges-nodeid.pt
├── node_mapping.pt                ├── labels-w-missing.pt
└── {feat_name}_feat.pt            ├── split.pt
                                   └── {feat_name}_feat.pt
```

## ⚡ Training and Evaluation

All experiments use frozen CLIP features with concatenated text and visual inputs. The learning rate, weight decay, number of layers, hidden size, and dropout are tuned per dataset with Optuna on the validation set. Because the best values depend on the hardware and software environment, we recommend running the search in your own setup.

Placeholders in angle brackets are to be filled in: `<lp_dataset>` and `<nc_dataset>` are folder names from the table above, and `<num_gpus>` is the number of GPUs.

**1. Hyperparameter search.** Each trial is scored on the validation set (MRR for link prediction, Macro-F1 for node classification), and the best configuration is written to `<search_dir>/best_params.json`.

```bash
# Link prediction (drop torchrun to use a single GPU)
torchrun --nproc_per_node <num_gpus> optuna_multibranch_lp_large.py --dataset <lp_dataset> \
  --n_trials <n_trials> --output_dir <search_dir>

# Node classification (launches torchrun internally)
python optuna_multibranch_nc_large.py --dataset <nc_dataset> --nproc_per_node <num_gpus> \
  --n_trials <n_trials> --output_dir <search_dir>
```

The search space is set with `--lr_min`, `--lr_max`, `--weight_decay_choices`, `--num_layers_choices`, `--hidden_dim_choices`, and `--dropout_choices`.

**2. Training.** Pass the selected hyperparameters. The `*_large.py` scripts sample training data per epoch and support multi-GPU training for large graphs; the other scripts train on a single GPU.

```bash
# Link prediction
torchrun --nproc_per_node <num_gpus> train_multibranch_lp_large.py --dataset <lp_dataset> \
  --lr <lr> --weight_decay <wd> --num_layers <L> --hidden_dim <d> --dropout <p> --save_path <checkpoint.pt>
python train_multibranch_lp.py --dataset <lp_dataset> \
  --lr <lr> --weight_decay <wd> --num_layers <L> --hidden_dim <d> --dropout <p> --save_path <checkpoint.pt>

# Node classification
torchrun --nproc_per_node <num_gpus> train_multibranch_nc_large.py --dataset <nc_dataset> \
  --lr <lr> --weight_decay <wd> --num_layers <L> --hidden_dim <d> --dropout <p> --save_path <checkpoint.pt>
python train_multibranch_nc.py --dataset <nc_dataset> \
  --lr <lr> --weight_decay <wd> --num_layers <L> --hidden_dim <d> --dropout <p> --save_path <checkpoint.pt>
```

Use `--n_epochs` to set the training length. On large graphs, lower `--batch_size` and raise `--grad_accum_steps` if GPU memory is limited.

**3. Evaluation.** `eval_task.py` evaluates a saved checkpoint on the validation and test splits. The architecture (depth, hidden size, decoder) is read from the checkpoint, and the weights are loaded strictly.

```bash
python eval_task.py --task lp --data_root data/<lp_dataset> --checkpoint <checkpoint.pt> \
  --full_lp_inference --output_json <metrics.json>
python eval_task.py --task nc --data_root data/<nc_dataset> --checkpoint <checkpoint.pt> \
  --output_json <metrics.json>
```

Link prediction reports MRR, Hits@10, and Hits@1 against the negative candidates provided by MM-GRAPH; node classification reports Accuracy and Macro-F1. All query edges and nodes are evaluated by default; `--eval_max_edges` / `--eval_max_nodes` subsample them on very large graphs. `--full_lp_inference` computes LP embeddings with full neighborhoods; without it, and for NC, neighbors are sampled with `--num_neighbors` per layer.

## 🔍 Support-Transition Diagnostic

The diagnostic is model-agnostic: it propagates the frozen text and visual features with a fixed mean operator $P=\tilde{D}^{-1}(A+A^{\top}+I)$ (training edges only for LP), computes a per-sample positive-negative margin for each modality at depths $k=0,\dots,K$, and assigns each sample one of four support states per depth. Counting state changes gives the Stable / One-transition / Multi-transition groups used in the paper's group-wise results.

Here `<name>` is any label for a diagnostic run, `<K>` is the maximum propagation depth, and `<task>` is `lp` or `nc`.

```bash
# 1. Per-sample margins and support states at each depth
python diagnostics/support_diagnostic.py --task nc --data_root data/<nc_dataset> --max_k <K> \
  --output diagnostic_outputs/<name>_agreement.json --groups_output diagnostic_outputs/<name>_agreement.pt
python diagnostics/support_diagnostic.py --task lp --data_root data/<lp_dataset> --max_k <K> \
  --output diagnostic_outputs/<name>_agreement.json --groups_output diagnostic_outputs/<name>_agreement.pt

# 2. Stable / One-transition / Multi-transition groups
python diagnostics/build_trajectory_groups.py --input_dir diagnostic_outputs \
  --output_dir trajectory_groups --datasets <name> [<name> ...]

# 3. Evaluate a trained checkpoint on each group
python layer_group_eval.py --task <task> --data_root data/<dataset> \
  --checkpoint <checkpoint.pt> --groups_pt trajectory_groups/<name>_trajectory_groups.pt --output_json <groups.json>
```

On large datasets, `--max_nodes` (NC), `--max_edges` and `--max_negs` (LP) subsample the evaluated samples and negatives; `0` uses all of them. Groups are computed once from frozen features and never enter training or model selection.

## 📂 Code

| Path | Contents |
| --- | --- |
| `model_multibranch_lp.py` | LACE-GNN encoder (projection, gated fusion, three-stream GraphSAGE, feature transformation) and LP decoder |
| `train_multibranch_lp.py`, `train_multibranch_nc.py` | Single-GPU training |
| `train_multibranch_lp_large.py`, `train_multibranch_nc_large.py` | Sampled and distributed training for large graphs |
| `optuna_multibranch_*_large.py` | Hyperparameter search |
| `eval_task.py` | LP and NC evaluation |
| `layer_group_eval.py` | Evaluation on support-transition groups |
| `diagnostics/` | Model-agnostic support-transition diagnostic and group construction |
| `data_lp.py`, `arguments_lp.py` | Data loading and shared arguments |

Some class names still use the working name MMGNN (for example `TeacherMMGNNMultiBranchLP`); they refer to LACE-GNN.

## 📝 Citation

```bibtex
@inproceedings{tu2027lacegnn,
  title     = {When Should Multimodal Graphs Fuse? Layer-Adaptive Cross-Modal Embedding for Multimodal Graph Learning},
  author    = {Tu, Jiarui and Chen, Jinpeng and Liu, ShaoKun and Zhou, Qimin and Yang, Zhenye and Zhou, Ruichen and Jin, Xiongnan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 🙏 Acknowledgments

We thank the authors of [MM-GRAPH](https://github.com/mm-graph-benchmark/mm-graph-benchmark) for the benchmark datasets and evaluation protocol, and the [DGL](https://www.dgl.ai/) team for the graph learning library. This project is released under the [Apache-2.0 license](LICENSE).
