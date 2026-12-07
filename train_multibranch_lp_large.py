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
import torch.nn.functional as F
from dgl.dataloading import DataLoader, NeighborSampler, as_edge_prediction_sampler, negative_sampler
from torch.nn.parallel import DistributedDataParallel

from data_lp import load_lp_dataset
from model_multibranch_lp import TeacherMMGNNMultiBranchLP
from train_multibranch_lp import compute_mrr, to_bidirected_with_reverse_mapping


def get_args():
    parser = argparse.ArgumentParser(description="Train MMGNN LP on large graphs with sampled epochs/eval.")
    default_project_root = os.path.dirname(os.path.abspath(__file__))

    parser.add_argument("--project_root", type=str, default=default_project_root)
    parser.add_argument("--dataset", type=str, default="books-lp")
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
    parser.add_argument("--neg_ratio", type=int, default=1)
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--log_steps", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, default="checkpoints/mmgnn_book_lp_large_best.pt")
    parser.add_argument("--grad_accum_steps", type=int, default=1)

    parser.add_argument("--train_edges_per_epoch", type=int, default=200000)
    parser.add_argument("--eval_max_edges", type=int, default=50000)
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


def trainable_parameters(model):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_tensor(values, max_items, generator):
    if max_items <= 0 or values.numel() <= max_items:
        return values
    idx = torch.randperm(values.numel(), generator=generator)[:max_items]
    return values[idx]


def sample_split(split, max_edges, generator):
    src = split["source_node"]
    if max_edges <= 0 or src.numel() <= max_edges:
        return split["source_node"], split["target_node"], split["target_node_neg"]
    idx = torch.randperm(src.numel(), generator=generator)[:max_edges]
    return split["source_node"][idx], split["target_node"][idx], split["target_node_neg"][idx]


@torch.no_grad()
def inference_sampled(model, graph, device, batch_size, modalities, args):
    sampler = NeighborSampler([args.num_neighbors] * args.num_layers, prefetch_node_feats=modalities)
    node_ids = torch.arange(graph.num_nodes(), device=device)
    dataloader = DataLoader(
        graph,
        node_ids,
        sampler,
        device=device,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    embeddings = torch.empty(graph.num_nodes(), getattr(model, "hidden_dim", args.hidden_dim), device=device)
    for _, output_nodes, blocks in dataloader:
        x_batch = {m: blocks[0].srcdata[m].float() for m in modalities}
        embeddings[output_nodes] = model.encode_blocks(blocks, x_batch)
    return embeddings


@torch.no_grad()
def evaluate_lp(model, graph, edge_split, device, args, max_edges):
    model.eval()
    modalities = ["text", "visual"] if args.modality == "concat" else [args.modality]
    node_emb = inference_sampled(model, graph, device, args.eval_batch_size, modalities, args)
    generator = torch.Generator().manual_seed(args.seed + 1000003)

    valid_src, valid_dst, valid_neg_dst = sample_split(edge_split["valid"], max_edges, generator)
    val_mrr, val_h10, val_h1 = compute_mrr(
        model=model,
        node_emb=node_emb,
        src=valid_src,
        dst=valid_dst,
        neg_dst=valid_neg_dst,
        device=device,
        batch_size=max(256, args.eval_batch_size // 4),
    )

    test_src, test_dst, test_neg_dst = sample_split(edge_split["test"], max_edges, generator)
    test_mrr, test_h10, test_h1 = compute_mrr(
        model=model,
        node_emb=node_emb,
        src=test_src,
        dst=test_dst,
        neg_dst=test_neg_dst,
        device=device,
        batch_size=max(256, args.eval_batch_size // 4),
    )
    return {
        "val_mrr": val_mrr,
        "val_hits@10": val_h10,
        "val_hits@1": val_h1,
        "test_mrr": test_mrr,
        "test_hits@10": test_h10,
        "test_hits@1": test_h1,
        "eval_edges": max_edges if max_edges > 0 else "full",
    }


def train_one_run(args, device, graph, reverse_eids, seed_edges, model, edge_split, modalities, distributed, rank, world_size):
    sampler = NeighborSampler([args.num_neighbors] * args.num_layers, prefetch_node_feats=list(modalities))
    sampler = as_edge_prediction_sampler(
        sampler,
        exclude="reverse_id",
        reverse_eids=reverse_eids,
        negative_sampler=negative_sampler.Uniform(args.neg_ratio),
    )
    optim_params = trainable_parameters(unwrap_model(model))
    if not optim_params:
        raise ValueError("The model has no trainable parameters.")
    optimizer = torch.optim.Adam(optim_params, lr=args.lr, weight_decay=args.weight_decay)

    best_val_mrr = -1.0
    best_test_metrics = None
    best_state = None
    latest_state = None
    history_path = args.save_path.replace(".pt", ".history.jsonl")
    if is_main_process(rank):
        os.makedirs(os.path.dirname(history_path) or ".", exist_ok=True)
        open(history_path, "w", encoding="utf-8").close()
    if distributed:
        dist.barrier()

    generator = torch.Generator().manual_seed(args.seed)
    seed_edges_cpu = seed_edges.cpu()

    for epoch in range(args.n_epochs):
        model.train()
        sampled_edges_cpu = sample_tensor(seed_edges_cpu, args.train_edges_per_epoch, generator)
        rank_edges_cpu = sampled_edges_cpu[rank::world_size].contiguous()
        sampled_edges = rank_edges_cpu.to(device)
        dataloader = DataLoader(
            graph,
            sampled_edges,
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
        for step_idx, (_, pair_graph, neg_pair_graph, blocks) in enumerate(dataloader, start=1):
            x_batch = {m: blocks[0].srcdata[m].float() for m in modalities}
            is_accum_boundary = step_idx % args.grad_accum_steps == 0 or step_idx == num_batches
            sync_context = (
                model.no_sync()
                if distributed and hasattr(model, "no_sync") and not is_accum_boundary
                else contextlib.nullcontext()
            )
            with sync_context:
                pos_score, neg_score = model(pair_graph, neg_pair_graph, blocks, x_batch)
                score = torch.cat([pos_score, neg_score], dim=0)
                labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)], dim=0)
                loss = F.binary_cross_entropy_with_logits(score, labels)
                (loss / args.grad_accum_steps).backward()

            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_parameters(unwrap_model(model)), 1.0)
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

        metrics = None
        improved = False
        if is_main_process(rank):
            eval_model = unwrap_model(model)
            should_save_latest = args.save_every > 0 and (epoch + 1) % args.save_every == 0
            if should_save_latest:
                latest_state = {k: v.detach().cpu() for k, v in eval_model.state_dict().items()}
                latest_path = args.save_path.replace(".pt", ".latest.pt")
                os.makedirs(os.path.dirname(latest_path) or ".", exist_ok=True)
                torch.save(latest_state, latest_path)

            should_eval = args.eval_interval > 0 and (epoch + 1) % args.eval_interval == 0
            if should_eval:
                max_edges = args.eval_max_edges
                if args.full_eval_interval > 0 and (epoch + 1) % args.full_eval_interval == 0:
                    max_edges = 0
                metrics = evaluate_lp(eval_model, graph, edge_split, device, args, max_edges)

                improved = metrics["val_mrr"] > best_val_mrr
                if improved:
                    best_val_mrr = metrics["val_mrr"]
                    best_test_metrics = {
                        "mrr": metrics["test_mrr"],
                        "hits@10": metrics["test_hits@10"],
                        "hits@1": metrics["test_hits@1"],
                        "eval_edges": metrics["eval_edges"],
                    }
                    best_state = {k: v.detach().cpu() for k, v in eval_model.state_dict().items()}

            row = {
                "epoch": epoch + 1,
                "train_loss": avg_loss,
                "train_edges": int(sampled_edges_cpu.numel()),
                "train_edges_per_rank": int(rank_edges_cpu.numel()),
                "world_size": world_size,
                "grad_accum_steps": args.grad_accum_steps,
                "eval_skipped": metrics is None,
                "is_best": improved,
            }
            if metrics is not None:
                row.update(metrics)
            with open(history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if metrics is None:
                print(
                    f"Epoch {epoch + 1:03d} | Loss {avg_loss:.4f} | TrainEdges {sampled_edges_cpu.numel()} | "
                    f"Eval skipped | LatestSaved {should_save_latest}",
                    flush=True,
                )
            else:
                print(
                    f"Epoch {epoch + 1:03d} | Loss {avg_loss:.4f} | TrainEdges {sampled_edges_cpu.numel()} | "
                    f"EvalEdges {metrics['eval_edges']} | "
                    f"Val MRR {metrics['val_mrr']:.4f} H@10 {metrics['val_hits@10']:.4f} H@1 {metrics['val_hits@1']:.4f} | "
                    f"Test MRR {metrics['test_mrr']:.4f} H@10 {metrics['test_hits@10']:.4f} H@1 {metrics['test_hits@1']:.4f}",
                    flush=True,
                )
        if distributed:
            dist.barrier()

    if not is_main_process(rank):
        return best_val_mrr, best_test_metrics

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    if best_state is None:
        best_state = latest_state if latest_state is not None else {k: v.detach().cpu() for k, v in unwrap_model(model).state_dict().items()}
    torch.save(best_state, args.save_path)
    final_metrics = None
    if args.final_full_eval:
        eval_model = unwrap_model(model)
        eval_model.load_state_dict(best_state)
        eval_model.to(device)
        final_metrics = evaluate_lp(eval_model, graph, edge_split, device, args, max_edges=0)

    with open(args.save_path.replace(".pt", ".json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_mrr": best_val_mrr,
                "best_test_metrics": best_test_metrics,
                "final_full_metrics": final_metrics,
                "sampled_training": {
                    "train_edges_per_epoch": args.train_edges_per_epoch,
                    "eval_max_edges": args.eval_max_edges,
                    "eval_interval": args.eval_interval,
                    "save_every": args.save_every,
                    "grad_accum_steps": args.grad_accum_steps,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSaved best model to {args.save_path}")
    print(f"Saved history to {history_path}")
    if best_test_metrics is None:
        print("Training-time evaluation was skipped; saved latest checkpoint as the final model.")
    else:
        print(
            f"Best Val MRR: {best_val_mrr:.4f} | "
            f"Best Test MRR: {best_test_metrics['mrr']:.4f} | "
            f"Hits@10: {best_test_metrics['hits@10']:.4f} | Hits@1: {best_test_metrics['hits@1']:.4f}"
        )
    if final_metrics is not None:
        print(
            f"Final Full Test MRR: {final_metrics['test_mrr']:.4f} | "
            f"Hits@10: {final_metrics['test_hits@10']:.4f} | Hits@1: {final_metrics['test_hits@1']:.4f}"
        )
    return best_val_mrr, best_test_metrics


def main():
    args = get_args()
    distributed, rank, local_rank, world_size = init_distributed()
    set_seed(args.seed)
    if distributed:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if is_main_process(rank):
        print(f"Using dataset root: {args.data_root}")
        print(f"Feature: {args.feat_name}")
        print(f"Device: {device}")
        print(f"Distributed: {distributed} world_size={world_size}")

    graph, x_dict, edge_split = load_lp_dataset(args.data_root, args.feat_name)
    modalities = ["text", "visual"] if args.modality == "concat" else [args.modality]
    for modality in modalities:
        graph.ndata[modality] = x_dict[modality]

    graph = dgl.remove_self_loop(graph)
    graph, reverse_eids = to_bidirected_with_reverse_mapping(graph)
    graph = graph.to(device)
    reverse_eids = reverse_eids.to(device)
    seed_edges = torch.arange(graph.num_edges(), device=device)

    in_dims = {modality: x_dict[modality].shape[1] for modality in modalities}
    model = TeacherMMGNNMultiBranchLP(in_dims=in_dims, cfg=args, modalities=modalities).to(device)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    train_one_run(args, device, graph, reverse_eids, seed_edges, model, edge_split, modalities, distributed, rank, world_size)
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
