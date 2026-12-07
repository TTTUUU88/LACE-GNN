<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
  <img src="assets/logo-light.png" width="520" alt="LACE-GNN">
</picture>

<h3>When Should Multimodal Graphs Fuse?<br>Layer-Adaptive Cross-modal Embedding for Multimodal Graph Learning</h3>

**AAAI 2027**

Jiarui Tu<sup>1</sup> · Jinpeng Chen<sup>1*</sup> · ShaoKun Liu<sup>2</sup> · Qimin Zhou<sup>1</sup> · Zhenye Yang<sup>1</sup> · Ruichen Zhou<sup>1</sup> · Xiongnan Jin<sup>3</sup>

<sup>1</sup>School of Computer Science, Beijing University of Posts and Telecommunications<br>
<sup>2</sup>The Hong Kong University of Science and Technology (Guangzhou)<br>
<sup>3</sup>National Engineering Laboratory of Big Data System Computing Technology, Shenzhen University<br>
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

The commands below reproduce the hyperparameters selected with Optuna on the validation sets. All runs use frozen CLIP features, concatenated text and visual inputs (`--modality concat`), 15 sampled neighbors per layer, an MLP link decoder, and 100 epochs. The two Book datasets use the distributed `*_large.py` scripts on 4 GPUs; the others run on a single GPU.

<details open>
<summary><b>Link prediction</b></summary>

```bash
# Book-LP (4 GPUs)
torchrun --nproc_per_node 4 train_multibranch_lp_large.py --dataset books-lp \
  --feat_name clip --modality concat --hidden_dim 512 --num_layers 4 --dropout 0.0 --decoder mlp \
  --batch_size 8 --grad_accum_steps 32 --train_edges_per_epoch 200000 --eval_batch_size 64 \
  --num_neighbors 15 --neg_ratio 1 --n_epochs 100 --lr 0.00011439974749291271 --weight_decay 0.0 \
  --eval_interval 5 --eval_max_edges 50000 --full_eval_interval 0 --save_every 5 \
  --save_path checkpoints/books_lp/lace_lp.pt

# Amazon-Cloth
python train_multibranch_lp.py --dataset cloth-copurchase \
  --feat_name clip --modality concat --hidden_dim 256 --num_layers 3 --dropout 0.0 --decoder mlp \
  --batch_size 1024 --num_neighbors 15 --neg_ratio 1 --n_epochs 100 \
  --lr 0.00023319244600406738 --weight_decay 1e-5 \
  --save_path checkpoints/cloth_lp/lace_lp.pt

# Amazon-Sports
python train_multibranch_lp.py --dataset sports-copurchase \
  --feat_name clip --modality concat --hidden_dim 768 --num_layers 2 --dropout 0.0 --decoder mlp \
  --batch_size 1024 --num_neighbors 15 --neg_ratio 1 --n_epochs 100 \
  --lr 0.0001357295597361869 --weight_decay 1e-5 \
  --save_path checkpoints/sports_lp/lace_lp.pt
```

</details>

<details open>
<summary><b>Node classification</b></summary>

```bash
# Book-NC (4 GPUs)
torchrun --nproc_per_node 4 train_multibranch_nc_large.py --dataset books-nc \
  --feat_name clip --modality concat --hidden_dim 512 --num_layers 4 --dropout 0.2 \
  --batch_size 1024 --grad_accum_steps 1 --train_nodes_per_epoch 200000 \
  --num_neighbors 15 --n_epochs 100 --lr 0.0005213720017944399 --weight_decay 1e-6 --patience 100 \
  --eval_interval 1 --eval_max_nodes 50000 --full_eval_interval 0 --save_every 0 \
  --save_path checkpoints/books_nc/lace_nc.pt

# Ele-Fashion
python train_multibranch_nc.py --dataset ele-fashion \
  --feat_name clip --modality concat --hidden_dim 768 --num_layers 3 --dropout 0.0 \
  --batch_size 1024 --num_neighbors 15 --n_epochs 100 \
  --lr 0.0003154723045940006 --weight_decay 1e-6 --patience 100 \
  --save_path checkpoints/fashion_nc/lace_nc.pt
```

</details>

**Evaluation.** `eval_task.py` evaluates a saved checkpoint on the test split. Pass the same `--num_layers` used in training; the hidden size is read from the checkpoint.

```bash
python eval_task.py --task lp --data_root data/books-lp --num_layers 4 \
  --checkpoint checkpoints/books_lp/lace_lp.pt --full_lp_inference --output_json results/books_lp.json
python eval_task.py --task nc --data_root data/books-nc --num_layers 4 \
  --checkpoint checkpoints/books_nc/lace_nc.pt --output_json results/books_nc.json
```

Link prediction reports MRR, Hits@10, and Hits@1 against the negative candidates provided by MM-GRAPH; node classification reports Accuracy and Macro-F1. By default, evaluation uses up to 50,000 test edges or nodes (`--eval_max_edges`, `--eval_max_nodes`); `--full_nc_eval` evaluates every test node.

**Hyperparameter search.** `optuna_multibranch_lp_large.py` and `optuna_multibranch_nc_large.py` run the Optuna search on the validation sets.

## 🔍 Support-Transition Diagnostic

The diagnostic is model-agnostic: it propagates the frozen text and visual features with a fixed mean operator $P=\tilde{D}^{-1}(A+A^{\top}+I)$ (training edges only for LP), computes a per-sample positive-negative margin for each modality at depths $k=0,\dots,4$, and assigns each sample one of four support states per depth. Counting state changes gives the Stable / One-transition / Multi-transition groups used in the paper's group-wise results.

```bash
# 1. Per-sample margins and support states at each depth
python diagnostics/support_diagnostic.py --task nc --data_root data/books-nc --feat_name clip \
  --eval_split test --max_k 4 --max_nodes 50000 \
  --output diagnostic_outputs/books_nc_agreement.json --groups_output diagnostic_outputs/books_nc_agreement.pt
python diagnostics/support_diagnostic.py --task lp --data_root data/books-lp --feat_name clip \
  --eval_split test --max_k 4 --max_edges 50000 --max_negs 0 \
  --output diagnostic_outputs/books_lp_agreement.json --groups_output diagnostic_outputs/books_lp_agreement.pt

# 2. Stable / One-transition / Multi-transition groups
python diagnostics/build_trajectory_groups.py --input_dir diagnostic_outputs \
  --output_dir trajectory_groups --datasets books_nc books_lp

# 3. Evaluate a trained checkpoint on each group
python layer_group_eval.py --task nc --data_root data/books-nc --num_layers 4 \
  --checkpoint checkpoints/books_nc/lace_nc.pt --groups_pt trajectory_groups/books_nc_trajectory_groups.pt \
  --output_json results/books_nc_groups.json
python layer_group_eval.py --task lp --data_root data/books-lp --num_layers 4 \
  --checkpoint checkpoints/books_lp/lace_lp.pt --groups_pt trajectory_groups/books_lp_trajectory_groups.pt \
  --output_json results/books_lp_groups.json
```

For the other datasets, drop the sampling limits (`--max_nodes 0` for NC, `--max_edges 0 --max_negs 0` for LP). Groups are computed once from frozen features and never enter training or model selection.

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

Some identifiers in the code still use the working name `mmgnn` (for example `TeacherMMGNNMultiBranchLP`); they refer to LACE-GNN.

## 📝 Citation

```bibtex
@inproceedings{tu2027lacegnn,
  title     = {When Should Multimodal Graphs Fuse? Layer-Adaptive Cross-modal Embedding for Multimodal Graph Learning},
  author    = {Tu, Jiarui and Chen, Jinpeng and Liu, ShaoKun and Zhou, Qimin and Yang, Zhenye and Zhou, Ruichen and Jin, Xiongnan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 🙏 Acknowledgments

We thank the authors of [MM-GRAPH](https://github.com/mm-graph-benchmark/mm-graph-benchmark) for the benchmark datasets and evaluation protocol, and the [DGL](https://www.dgl.ai/) team for the graph learning library. This project is released under the [Apache-2.0 license](LICENSE).
