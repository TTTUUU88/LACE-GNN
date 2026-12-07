import argparse
import os
import random

import dgl
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.dataloading import DataLoader, NeighborSampler

from data_lp import load_feat, split_modal_feat
from model_multibranch_lp import TeacherMMGNNMultiBranchLP


def get_args():
    parser = argparse.ArgumentParser()

    default_project_root = os.path.dirname(os.path.abspath(__file__))

    parser.add_argument("--project_root", type=str, default=default_project_root)
    parser.add_argument("--dataset", type=str, default="ele-fashion")
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="if None -> {project_root}/data/{dataset}",
    )

    parser.add_argument(
        "--feat_name",
        type=str,
        default="clip",
        choices=["clip", "imagebind", "t5dino", "t5vit"],
    )
    parser.add_argument(
        "--modality",
        type=str,
        default="concat",
        choices=["text", "visual", "concat"],
    )

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--decoder", type=str, default="mlp", choices=["mlp", "dot"])
    parser.add_argument("--gate_hidden", type=int, default=128)
    parser.add_argument("--fs_hidden", type=int, default=256)

    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_neighbors", type=int, default=15)
    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--log_steps", type=int, default=1)
    parser.add_argument("--patience", type=int, default=10)

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save_path",
        type=str,
        default="checkpoints/lace_nc.pt",
        help="path to save best node classification checkpoint",
    )

    args = parser.parse_args()

    if args.data_root is None:
        args.data_root = os.path.join(args.project_root, "data", args.dataset)

    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_nc_dataset(root, feat_name):
    feat = load_feat(root, feat_name)
    x_dict = split_modal_feat(feat)

    edge_path = os.path.join(root, "nc_edges-nodeid.pt")
    label_path = os.path.join(root, "labels-w-missing.pt")
    split_path = os.path.join(root, "split.pt")

    edges = torch.as_tensor(torch.load(edge_path, map_location="cpu"), dtype=torch.long)
    labels = torch.as_tensor(torch.load(label_path, map_location="cpu"), dtype=torch.long)
    split = torch.load(split_path, map_location="cpu")

    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"{edge_path} must have shape [num_edges, 2], got {tuple(edges.shape)}")

    num_nodes = feat.shape[0]
    g = dgl.graph((edges[:, 0], edges[:, 1]), num_nodes=num_nodes)
    g = dgl.remove_self_loop(g)
    g = dgl.to_simple(dgl.add_reverse_edges(g))

    split_idx = {
        key: torch.as_tensor(value, dtype=torch.long)
        for key, value in split.items()
    }

    return g, x_dict, labels, split_idx


def get_modalities(modality):
    if modality == "concat":
        return ["text", "visual"]
    return [modality]


def remap_labels(labels):
    valid_labels = labels[labels >= 0]
    classes = torch.unique(valid_labels, sorted=True)

    remapped = torch.full_like(labels, fill_value=-1)
    for new_idx, old_idx in enumerate(classes.tolist()):
        remapped[labels == old_idx] = new_idx

    return remapped, classes


def compute_metrics(logits, labels):
    pred = logits.argmax(dim=-1)
    acc = (pred == labels).float().mean().item()

    num_classes = logits.shape[1]
    conf = torch.bincount(
        labels * num_classes + pred,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes).float()

    tp = conf.diag()
    fp = conf.sum(dim=0) - tp
    fn = conf.sum(dim=1) - tp

    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
    macro_f1 = f1.mean().item()

    return acc, macro_f1


class NodeClassifier(nn.Module):
    def __init__(self, encoder, hidden_dim, num_classes):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, blocks, x_dict):
        emb = self.encoder.encode_blocks(blocks, x_dict)
        return self.classifier(emb)

    @torch.no_grad()
    def inference(self, g, device, batch_size):
        emb = self.encoder.inference(g, device, batch_size)
        return self.classifier(emb.to(device)).cpu()


def evaluate(model, g, labels, split_idx, device, eval_batch_size, split_name):
    model.eval()
    logits = model.inference(g, device, eval_batch_size)
    idx = split_idx[split_name]
    split_logits = logits[idx]
    split_labels = labels[idx]
    loss = F.cross_entropy(split_logits, split_labels).item()
    acc, macro_f1 = compute_metrics(split_logits, split_labels)
    return loss, acc, macro_f1


def main():
    args = get_args()
    set_seed(args.seed)

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    modalities = get_modalities(args.modality)

    print(f"Using dataset root: {args.data_root}")
    print(f"Feature: {args.feat_name}")
    print(f"Modalities: {modalities}")
    print(f"Device: {device}")

    g, x_dict, labels, split_idx = load_nc_dataset(args.data_root, args.feat_name)
    labels, class_values = remap_labels(labels)

    for modality in modalities:
        g.ndata[modality] = x_dict[modality]

    train_idx = split_idx["train_idx"]
    val_idx = split_idx["val_idx"]
    test_idx = split_idx["test_idx"]

    valid_train = labels[train_idx] >= 0
    valid_val = labels[val_idx] >= 0
    valid_test = labels[test_idx] >= 0
    train_idx = train_idx[valid_train]
    val_idx = val_idx[valid_val]
    test_idx = test_idx[valid_test]
    split_idx = {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }

    sampler = NeighborSampler(
        [args.num_neighbors] * args.num_layers,
        prefetch_node_feats=modalities,
    )
    dataloader = DataLoader(
        g,
        train_idx,
        sampler,
        device=device,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )

    in_dims = {modality: x_dict[modality].shape[1] for modality in modalities}
    encoder = TeacherMMGNNMultiBranchLP(
        in_dims=in_dims,
        cfg=args,
        modalities=modalities,
    ).to(device)
    model = NodeClassifier(
        encoder=encoder,
        hidden_dim=args.hidden_dim,
        num_classes=int(class_values.numel()),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    labels_device = labels.to(device)
    g = g.to(device)

    best_val_f1 = -1.0
    best_epoch = -1
    best_state = None
    patience_count = 0

    for epoch in range(args.n_epochs):
        model.train()
        total_loss = 0.0
        total_steps = 0

        for input_nodes, output_nodes, blocks in dataloader:
            x_batch = {
                modality: blocks[0].srcdata[modality].float()
                for modality in modalities
            }
            batch_labels = labels_device[output_nodes]

            logits = model(blocks, x_batch)
            loss = F.cross_entropy(logits, batch_labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1

        avg_loss = total_loss / max(total_steps, 1)

        if (epoch + 1) % args.log_steps != 0:
            continue

        val_loss, val_acc, val_f1 = evaluate(
            model,
            g,
            labels,
            split_idx,
            device,
            args.eval_batch_size,
            "val_idx",
        )
        test_loss, test_acc, test_f1 = evaluate(
            model,
            g,
            labels,
            split_idx,
            device,
            args.eval_batch_size,
            "test_idx",
        )

        print(
            f"Epoch {epoch + 1:03d} | "
            f"Train Loss {avg_loss:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {val_acc:.4f} Macro-F1 {val_f1:.4f} | "
            f"Test Loss {test_loss:.4f} Acc {test_acc:.4f} Macro-F1 {test_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            patience_count = 0
            best_state = {
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "class_values": class_values.cpu(),
                "modalities": modalities,
                "feat_name": args.feat_name,
                "args": vars(args),
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "test_acc": test_acc,
                "test_macro_f1": test_f1,
            }
            torch.save(best_state, args.save_path)
        else:
            patience_count += 1

        if patience_count >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    if best_state is None:
        raise RuntimeError("Training finished without any evaluation checkpoint.")

    print(f"\nSaved best model to {args.save_path}")
    print(
        f"Best Epoch {best_epoch:03d} | "
        f"Val Acc {best_state['val_acc']:.4f} | "
        f"Val Macro-F1 {best_state['val_macro_f1']:.4f} | "
        f"Test Acc {best_state['test_acc']:.4f} | "
        f"Test Macro-F1 {best_state['test_macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
