import argparse
import contextlib
import datetime
import json
import os
import random

import dgl
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from dgl.dataloading import DataLoader, NeighborSampler
from torch.nn.parallel import DistributedDataParallel

from data_lp import load_feat, split_modal_feat
from model_multibranch_lp import TeacherMMGNNMultiBranchLP
from train_multibranch_nc import NodeClassifier, compute_metrics, evaluate, get_modalities, remap_labels


def get_args():
    parser = argparse.ArgumentParser(description="Train MMGNN NC on large graphs with sampled epochs/eval.")
    default_project_root = os.path.dirname(os.path.abspath(__file__))

    parser.add_argument("--project_root", type=str, default=default_project_root)
    parser.add_argument("--dataset", type=str, default="books-nc")
    parser.add_argument("--data_root", type=str, default=None, help="if None -> {project_root}/data/{dataset}")
    parser.add_argument("--feat_name", type=str, default="clip", choices=["clip", "imagebind", "t5dino", "t5vit"])
    parser.add_argument("--modality", type=str, default="concat", choices=["text", "visual", "concat"])

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--decoder", type=str, default="mlp", choices=["mlp", "dot"])
    parser.add_argument("--gate_hidden", type=int, default=128)
    parser.add_argument("--fs_hidden", type=int, default=256)

    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_neighbors", type=int, default=15)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--log_steps", type=int, default=1)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, default="checkpoints/mmgnn_nc_large_best.pt")
    parser.add_argument("--grad_accum_steps", type=int, default=1)

    parser.add_argument("--train_nodes_per_epoch", type=int, default=200000)
    parser.add_argument("--eval_max_nodes", type=int, default=50000)
    parser.add_argument("--full_eval_interval", type=int, default=0)
    parser.add_argument("--eval_interval", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=1)
    parser.add_argument("--final_full_eval", action="store_true")

    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = os.path.join(args.project_root, "data", args.dataset)
    return args


def init_distributed():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 0, 1
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=4))
    return True, rank, local_rank, world_size


def is_main_process(rank):
    return rank == 0


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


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

    graph = dgl.graph((edges[:, 0], edges[:, 1]), num_nodes=feat.shape[0])
    graph = dgl.remove_self_loop(graph)
    graph = dgl.to_simple(dgl.add_reverse_edges(graph))

    split_idx = {key: torch.as_tensor(value, dtype=torch.long) for key, value in split.items()}
    return graph, x_dict, labels, split_idx


def sample_idx(idx, max_items, generator):
    if max_items <= 0 or idx.numel() <= max_items:
        return idx
    perm = torch.randperm(idx.numel(), generator=generator)[:max_items]
    return idx[perm]


@torch.no_grad()
def evaluate_sampled(model, graph, labels_device, split_idx, device, args, split_name, modalities, generator):
    model.eval()
    idx = sample_idx(split_idx[split_name], args.eval_max_nodes, generator).to(device)
    sampler = NeighborSampler([args.num_neighbors] * args.num_layers, prefetch_node_feats=modalities)
    dataloader = DataLoader(
        graph,
        idx,
        sampler,
        device=device,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    logits_list = []
    labels_list = []
    total_loss = 0.0
    total_nodes = 0
    for _, output_nodes, blocks in dataloader:
        x_batch = {modality: blocks[0].srcdata[modality].float() for modality in modalities}
        logits = model(blocks, x_batch)
        batch_labels = labels_device[output_nodes]
        loss = F.cross_entropy(logits, batch_labels, reduction="sum")
        total_loss += loss.item()
        total_nodes += int(output_nodes.numel())
        logits_list.append(logits.cpu())
        labels_list.append(batch_labels.cpu())

    logits_all = torch.cat(logits_list, dim=0)
    labels_all = torch.cat(labels_list, dim=0)
    acc, macro_f1 = compute_metrics(logits_all, labels_all)
    return total_loss / max(total_nodes, 1), acc, macro_f1, int(labels_all.numel())


def main():
    args = get_args()
    distributed, rank, local_rank, world_size = init_distributed()
    set_seed(args.seed)

    if distributed:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    modalities = get_modalities(args.modality)

    if is_main_process(rank):
        print(f"Using dataset root: {args.data_root}")
        print(f"Feature: {args.feat_name}")
        print(f"Modalities: {modalities}")
        print(f"Device: {device}")
        print(f"Distributed: {distributed} world_size={world_size}")

    graph, x_dict, labels, split_idx = load_nc_dataset(args.data_root, args.feat_name)
    labels, class_values = remap_labels(labels)

    for modality in modalities:
        graph.ndata[modality] = x_dict[modality]

    split_idx = {
        "train_idx": split_idx["train_idx"][labels[split_idx["train_idx"]] >= 0],
        "val_idx": split_idx["val_idx"][labels[split_idx["val_idx"]] >= 0],
        "test_idx": split_idx["test_idx"][labels[split_idx["test_idx"]] >= 0],
    }

    in_dims = {modality: x_dict[modality].shape[1] for modality in modalities}
    encoder = TeacherMMGNNMultiBranchLP(in_dims=in_dims, cfg=args, modalities=modalities).to(device)
    model = NodeClassifier(encoder=encoder, hidden_dim=args.hidden_dim, num_classes=int(class_values.numel())).to(device)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    labels_device = labels.to(device)
    graph = graph.to(device)
    sampler = NeighborSampler([args.num_neighbors] * args.num_layers, prefetch_node_feats=modalities)

    best_val_f1 = -1.0
    best_epoch = -1
    best_state = None
    best_test_metrics = None
    latest_state = None
    patience_count = 0
    history_path = args.save_path.replace(".pt", ".history.jsonl")
    if is_main_process(rank):
        os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)
        open(history_path, "w", encoding="utf-8").close()
    if distributed:
        dist.barrier()

    generator = torch.Generator().manual_seed(args.seed)
    eval_generator = torch.Generator().manual_seed(args.seed + 1000003)

    for epoch in range(args.n_epochs):
        model.train()
        train_idx_cpu = sample_idx(split_idx["train_idx"], args.train_nodes_per_epoch, generator)
        rank_train_idx_cpu = train_idx_cpu[rank::world_size].contiguous()
        train_idx = rank_train_idx_cpu.to(device)
        dataloader = DataLoader(
            graph,
            train_idx,
            sampler,
            device=device,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )

        total_loss = 0.0
        total_steps = 0
        optimizer.zero_grad()
        num_batches = len(dataloader)
        for step_idx, (_, output_nodes, blocks) in enumerate(dataloader, start=1):
            x_batch = {modality: blocks[0].srcdata[modality].float() for modality in modalities}
            is_accum_boundary = step_idx % args.grad_accum_steps == 0 or step_idx == num_batches
            sync_context = (
                model.no_sync()
                if distributed and hasattr(model, "no_sync") and not is_accum_boundary
                else contextlib.nullcontext()
            )
            with sync_context:
                logits = model(blocks, x_batch)
                loss = F.cross_entropy(logits, labels_device[output_nodes])
                (loss / args.grad_accum_steps).backward()

            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item()
            total_steps += 1

        avg_loss = total_loss / max(total_steps, 1)
        if distributed:
            stats = torch.tensor([total_loss, total_steps], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            avg_loss = (stats[0] / stats[1].clamp_min(1.0)).item()

        if (epoch + 1) % args.log_steps != 0:
            continue

        improved = False
        if is_main_process(rank):
            eval_model = unwrap_model(model)
            should_save_latest = args.save_every > 0 and (epoch + 1) % args.save_every == 0
            if should_save_latest:
                latest_state = {
                    "model_state_dict": {k: v.detach().cpu() for k, v in eval_model.state_dict().items()},
                    "class_values": class_values.cpu(),
                    "modalities": modalities,
                    "feat_name": args.feat_name,
                    "args": vars(args),
                }
                latest_path = args.save_path.replace(".pt", ".latest.pt")
                os.makedirs(os.path.dirname(latest_path) or ".", exist_ok=True)
                torch.save(latest_state, latest_path)

            should_eval = args.eval_interval > 0 and (epoch + 1) % args.eval_interval == 0
            if should_eval:
                run_full = args.eval_max_nodes <= 0 or (
                    args.full_eval_interval > 0 and (epoch + 1) % args.full_eval_interval == 0
                )
                if run_full:
                    val_loss, val_acc, val_f1 = evaluate(
                        eval_model, graph, labels, split_idx, device, args.eval_batch_size, "val_idx"
                    )
                    test_loss, test_acc, test_f1 = evaluate(
                        eval_model, graph, labels, split_idx, device, args.eval_batch_size, "test_idx"
                    )
                    val_nodes = int(split_idx["val_idx"].numel())
                    test_nodes = int(split_idx["test_idx"].numel())
                    eval_mode = "full"
                else:
                    val_loss, val_acc, val_f1, val_nodes = evaluate_sampled(
                        eval_model, graph, labels_device, split_idx, device, args, "val_idx", modalities, eval_generator
                    )
                    test_loss, test_acc, test_f1, test_nodes = evaluate_sampled(
                        eval_model, graph, labels_device, split_idx, device, args, "test_idx", modalities, eval_generator
                    )
                    eval_mode = "sampled"

                improved = val_f1 > best_val_f1
                if improved:
                    best_val_f1 = val_f1
                    best_epoch = epoch + 1
                    patience_count = 0
                    best_test_metrics = {
                        "loss": test_loss,
                        "acc": test_acc,
                        "macro_f1": test_f1,
                        "eval_mode": eval_mode,
                        "eval_nodes": test_nodes,
                    }
                    best_state = {
                        "model_state_dict": {k: v.detach().cpu() for k, v in eval_model.state_dict().items()},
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
            else:
                val_loss = val_acc = val_f1 = val_nodes = None
                test_loss = test_acc = test_f1 = test_nodes = None
                eval_mode = "skipped"

            row = {
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "train_nodes": int(train_idx_cpu.numel()),
                "train_nodes_per_rank": int(rank_train_idx_cpu.numel()),
                "world_size": world_size,
                "grad_accum_steps": args.grad_accum_steps,
                "eval_skipped": not should_eval,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "val_nodes": val_nodes,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_macro_f1": test_f1,
                "test_nodes": test_nodes,
                "eval_mode": eval_mode,
                "is_best": improved,
            }
            with open(history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            print(
                f"Epoch {epoch + 1:03d} | Train Loss {avg_loss:.4f} | TrainNodes {train_idx_cpu.numel()} | "
                + (
                    f"Eval skipped | LatestSaved {should_save_latest}"
                    if not should_eval
                    else f"Eval {eval_mode} | Val Acc {val_acc:.4f} Macro-F1 {val_f1:.4f} | "
                    f"Test Acc {test_acc:.4f} Macro-F1 {test_f1:.4f}"
                ),
                flush=True,
            )

            should_stop = should_eval and patience_count >= args.patience
        else:
            should_stop = False
        if distributed:
            stop_tensor = torch.tensor(int(should_stop), device=device)
            dist.broadcast(stop_tensor, src=0)
            should_stop = bool(stop_tensor.item())
            dist.barrier()
        if should_stop:
            if is_main_process(rank):
                print(f"Early stopping at epoch {epoch + 1}")
            break

    if not is_main_process(rank):
        if distributed:
            dist.destroy_process_group()
        return

    if best_state is None:
        best_state = latest_state
    if best_state is None:
        eval_model = unwrap_model(model)
        best_state = {
            "model_state_dict": {k: v.detach().cpu() for k, v in eval_model.state_dict().items()},
            "class_values": class_values.cpu(),
            "modalities": modalities,
            "feat_name": args.feat_name,
            "args": vars(args),
        }

    final_full_metrics = None
    if args.final_full_eval:
        eval_model = unwrap_model(model)
        eval_model.load_state_dict(best_state["model_state_dict"])
        eval_model.to(device)
        val_loss, val_acc, val_f1 = evaluate(eval_model, graph, labels, split_idx, device, args.eval_batch_size, "val_idx")
        test_loss, test_acc, test_f1 = evaluate(eval_model, graph, labels, split_idx, device, args.eval_batch_size, "test_idx")
        final_full_metrics = {
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_macro_f1": test_f1,
        }

    with open(args.save_path.replace(".pt", ".json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "best_test_metrics": best_test_metrics,
                "final_full_metrics": final_full_metrics,
                "sampled_training": {
                    "train_nodes_per_epoch": args.train_nodes_per_epoch,
                    "eval_max_nodes": args.eval_max_nodes,
                    "eval_interval": args.eval_interval,
                    "save_every": args.save_every,
                },
                "modalities": modalities,
                "feat_name": args.feat_name,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSaved best model to {args.save_path}")
    print(f"Saved history to {history_path}")
    if best_test_metrics is None:
        torch.save(best_state, args.save_path)
        print("Training-time evaluation was skipped; saved latest checkpoint as the final model.")
    else:
        print(
            f"Best Epoch {best_epoch:03d} | Val Macro-F1 {best_val_f1:.4f} | "
            f"Test Acc {best_test_metrics['acc']:.4f} | Test Macro-F1 {best_test_metrics['macro_f1']:.4f}"
        )
    if final_full_metrics is not None:
        print(
            f"Final Full Test Acc {final_full_metrics['test_acc']:.4f} | "
            f"Macro-F1 {final_full_metrics['test_macro_f1']:.4f}"
        )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
