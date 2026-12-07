import argparse
import importlib
import json
import os
import random
import sys
import time
from types import SimpleNamespace

import dgl
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from dgl.dataloading import DataLoader, NeighborSampler


def parse_args():
    parser = argparse.ArgumentParser(description="LACE-GNN checkpoint evaluator for node classification and link prediction.")
    parser.add_argument("--task", choices=["lp", "nc"], required=True)
    parser.add_argument("--project_root", type=str, default=None, help="Project root that contains the model code.")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--feat_name", type=str, default="clip")
    parser.add_argument("--modality", type=str, default="concat", choices=["text", "visual", "concat"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_json", type=str, default=None)

    parser.add_argument("--hidden_dim", type=int, default=None, help="Read from the checkpoint when omitted.")
    parser.add_argument("--num_layers", type=int, default=None, help="Read from the checkpoint when omitted.")
    parser.add_argument("--num_neighbors", type=int, default=15)
    parser.add_argument("--eval_num_neighbors", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--eval_edge_batch_size", type=int, default=128)
    parser.add_argument("--eval_max_edges", type=int, default=0, help="Subsample LP query edges; <=0 uses all.")
    parser.add_argument("--eval_max_nodes", type=int, default=0, help="Subsample NC nodes; <=0 uses all.")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--decoder", type=str, default=None, choices=["dot", "mlp"], help="Read from the checkpoint when omitted.")
    parser.add_argument("--gate_hidden", type=int, default=None, help="Read from the checkpoint when omitted.")
    parser.add_argument("--fs_hidden", type=int, default=None, help="Read from the checkpoint when omitted.")
    parser.add_argument("--full_lp_inference", action="store_true", help="Use whole-graph inference for LP.")
    parser.add_argument("--full_nc_eval", action="store_true", help="Evaluate all val/test nodes for NC (ignores --eval_max_nodes).")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed():
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 0, 1
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return True, rank, local_rank, world_size


def is_main_process(rank):
    return rank == 0


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    size_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    return {
        "total": int(total),
        "trainable": int(trainable),
        "non_trainable": int(total - trainable),
        "size_mb": float(size_bytes / (1024 ** 2)),
    }


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def start_timer(device, distributed=False):
    sync_device(device)
    if distributed:
        dist.barrier()
    return time.perf_counter()


def stop_timer(start, device, distributed=False):
    sync_device(device)
    if distributed:
        dist.barrier()
    elapsed = time.perf_counter() - start
    if not distributed:
        return {"seconds": float(elapsed)}

    elapsed_tensor = torch.tensor(elapsed, dtype=torch.float64, device=device)
    min_tensor = elapsed_tensor.clone()
    max_tensor = elapsed_tensor.clone()
    sum_tensor = elapsed_tensor.clone()
    dist.all_reduce(min_tensor, op=dist.ReduceOp.MIN)
    dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(sum_tensor, op=dist.ReduceOp.SUM)
    return {
        "seconds": float(max_tensor.item()),
        "seconds_min_rank": float(min_tensor.item()),
        "seconds_avg_rank": float((sum_tensor / dist.get_world_size()).item()),
        "seconds_local_rank": float(elapsed),
    }


def add_throughput(timing, task, results):
    if task == "lp":
        item_count = int(results.get("val_edges", 0)) + int(results.get("test_edges", 0))
        item_type = "edges"
    else:
        item_count = int(results.get("val_nodes", 0)) + int(results.get("test_nodes", 0))
        item_type = "nodes"
    seconds = max(float(timing.get("seconds", 0.0)), 1e-12)
    timing.update(
        {
            "timed_region": "val_and_test_model_forward_plus_metric_computation",
            "items": item_count,
            "item_type": item_type,
            "items_per_second": float(item_count / seconds),
        }
    )
    return timing


def prepend_project_root(project_root):
    if project_root:
        project_root = os.path.abspath(project_root)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
        meta = checkpoint
    else:
        state = checkpoint
        meta = {}
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format at {path}: {type(checkpoint)}")
    normalized = {}
    for key, value in state.items():
        normalized[key.removeprefix("module.")] = value
    return normalized, meta


def infer_architecture(state, args):
    """Fill architecture arguments that were not given on the command line from the checkpoint."""
    prefix = "encoder." if any(key.startswith("encoder.") for key in state) else ""
    layer_ids = {
        int(key[len(prefix) + len("layers."):].split(".", 1)[0])
        for key in state
        if key.startswith(prefix + "layers.")
    }
    if not layer_ids:
        raise ValueError(f"No encoder layers found in checkpoint {args.checkpoint}.")
    first = f"{prefix}layers.0."
    modality = split_modalities(args.modality)[0]
    inferred = {
        "num_layers": max(layer_ids) + 1,
        "hidden_dim": int(state[f"{first}mp.{modality}.weight"].shape[0]),
        "gate_hidden": int(state[f"{first}gate.{modality}.0.weight"].shape[0]),
        "fs_hidden": int(state[f"{first}ft_fused.net.0.weight"].shape[0]),
        "decoder": "mlp" if f"{prefix}predictor.0.weight" in state else "dot",
    }
    for name, value in inferred.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def sample_tensor(values, max_items, generator):
    if max_items <= 0 or values.numel() <= max_items:
        return values
    idx = torch.randperm(values.numel(), generator=generator)[:max_items]
    return values[idx]


def split_modalities(modality):
    if modality == "concat":
        return ["text", "visual"]
    return [modality]


def build_bidirected_graph(graph):
    graph = dgl.remove_self_loop(graph)
    graph = dgl.to_simple(dgl.add_reverse_edges(graph))
    return graph


def load_lp_data(args):
    data_lp = importlib.import_module("data_lp")
    graph, x_dict, edge_split = data_lp.load_lp_dataset(args.data_root, args.feat_name)
    return graph, x_dict, edge_split


def load_nc_data(args):
    train_nc = importlib.import_module("train_multibranch_nc")
    graph, x_dict, labels, split_idx = train_nc.load_nc_dataset(args.data_root, args.feat_name)
    labels, class_values = train_nc.remap_labels(labels)
    split_idx = {
        "train_idx": split_idx["train_idx"][labels[split_idx["train_idx"]] >= 0],
        "val_idx": split_idx["val_idx"][labels[split_idx["val_idx"]] >= 0],
        "test_idx": split_idx["test_idx"][labels[split_idx["test_idx"]] >= 0],
    }
    return graph, x_dict, labels, split_idx, class_values


def build_lp_model(args, input_dims, state):
    infer_architecture(state, args)
    model_mod = importlib.import_module("model_multibranch_lp")
    cfg = SimpleNamespace(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        decoder=args.decoder,
        gate_hidden=args.gate_hidden,
        fs_hidden=args.fs_hidden,
    )
    return model_mod.TeacherMMGNNMultiBranchLP(
        in_dims=input_dims,
        cfg=cfg,
        modalities=split_modalities(args.modality),
    )


class MMGNNNodeClassifier(nn.Module):
    def __init__(self, encoder, hidden_dim, num_classes):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def encode_blocks(self, blocks, x_dict):
        return self.encoder.encode_blocks(blocks, x_dict)

    def forward(self, blocks, x_dict):
        return self.classifier(self.encoder.encode_blocks(blocks, x_dict))

    @torch.no_grad()
    def inference(self, graph, device, batch_size, modalities):
        emb = self.encoder.inference(graph, device, batch_size)
        return self.classifier(emb.to(device)).cpu()


def build_nc_model(args, input_dims, num_classes, state):
    infer_architecture(state, args)
    model_mod = importlib.import_module("model_multibranch_lp")
    cfg = SimpleNamespace(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        decoder=args.decoder,
        gate_hidden=args.gate_hidden,
        fs_hidden=args.fs_hidden,
    )
    encoder = model_mod.TeacherMMGNNMultiBranchLP(
        in_dims=input_dims,
        cfg=cfg,
        modalities=split_modalities(args.modality),
    )
    return MMGNNNodeClassifier(encoder, args.hidden_dim, num_classes)


def load_state(model, state):
    # Strict loading: a checkpoint that does not match the model configuration is an error.
    model.load_state_dict(state, strict=True)


@torch.no_grad()
def encode_output_nodes(model, graph, output_node_ids, device, args, modalities):
    fanout = args.num_neighbors if args.eval_num_neighbors is None else args.eval_num_neighbors
    sampler = NeighborSampler([fanout] * args.num_layers, prefetch_node_feats=modalities)
    # Sort the requested nodes so that batch outputs can be located with searchsorted,
    # then restore the caller's order at the end.
    sorted_ids, order = torch.sort(output_node_ids)
    dataloader = DataLoader(
        graph,
        sorted_ids,
        sampler,
        device=device,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    hidden_dim = getattr(model, "d_model", None)
    hidden_dim = hidden_dim or getattr(getattr(model, "encoder", None), "d_model", None)
    sorted_embeddings = torch.empty(sorted_ids.numel(), hidden_dim, device=device)
    for _, output_nodes, blocks in dataloader:
        x_batch = {m: blocks[0].srcdata[m].float() for m in modalities}
        pos = torch.searchsorted(sorted_ids, output_nodes)
        sorted_embeddings[pos] = model.encode_blocks(blocks, x_batch)
    embeddings = torch.empty_like(sorted_embeddings)
    embeddings[order] = sorted_embeddings
    return embeddings


def decode_pair_scores(model, h_src, h_dst):
    decoder_type = getattr(model, "decoder_type", None)
    if decoder_type is None and hasattr(model, "encoder"):
        decoder_type = getattr(model.encoder, "decoder_type", None)
    predictor = getattr(model, "predictor", None)
    if predictor is None and hasattr(model, "encoder"):
        predictor = getattr(model.encoder, "predictor", None)
    if decoder_type == "mlp":
        return predictor(h_src * h_dst).squeeze(-1)
    return (h_src * h_dst).sum(dim=-1)


@torch.no_grad()
def compute_lp_metric_sums_local(model, graph, src, dst, neg_dst, device, args, modalities):
    rr_sum = 0.0
    hits10_sum = 0.0
    hits1_sum = 0.0
    total = int(src.numel())

    for start in range(0, total, args.eval_edge_batch_size):
        end = min(start + args.eval_edge_batch_size, total)
        src_batch = src[start:end].to(device)
        dst_batch = dst[start:end].to(device)
        neg_batch = neg_dst[start:end].to(device)
        all_dst = torch.cat([dst_batch[:, None], neg_batch], dim=1)
        unique_nodes = torch.unique(torch.cat([src_batch, all_dst.reshape(-1)]), sorted=True)
        node_emb = encode_output_nodes(model, graph, unique_nodes, device, args, modalities)

        src_pos = torch.searchsorted(unique_nodes, src_batch)
        dst_pos = torch.searchsorted(unique_nodes, all_dst.reshape(-1)).view(*all_dst.shape)
        pred = decode_pair_scores(model, node_emb[src_pos][:, None, :], node_emb[dst_pos])
        y_pred_pos = pred[:, 0:1]
        y_pred_neg = pred[:, 1:]
        optimistic_rank = (y_pred_neg > y_pred_pos).sum(dim=1)
        pessimistic_rank = (y_pred_neg >= y_pred_pos).sum(dim=1)
        ranking = 0.5 * (optimistic_rank + pessimistic_rank).float() + 1.0
        rr_sum += (1.0 / ranking).sum().item()
        hits10_sum += (ranking <= 10).float().sum().item()
        hits1_sum += (ranking <= 1).float().sum().item()

    return rr_sum, hits10_sum, hits1_sum, total


@torch.no_grad()
def compute_lp_metric_sums_full(model, graph, src, dst, neg_dst, device, args, modalities):
    node_emb = model.inference(graph, device, args.eval_batch_size)
    rr_sum = 0.0
    hits10_sum = 0.0
    hits1_sum = 0.0
    total = int(src.numel())
    node_emb = node_emb.to(device)
    for start in range(0, total, max(256, args.eval_batch_size // 4)):
        end = min(start + max(256, args.eval_batch_size // 4), total)
        src_batch = src[start:end].to(device)
        dst_batch = dst[start:end].to(device)
        neg_batch = neg_dst[start:end].to(device)
        all_dst = torch.cat([dst_batch[:, None], neg_batch], dim=1)
        pred = decode_pair_scores(model, node_emb[src_batch][:, None, :], node_emb[all_dst.reshape(-1)].view(*all_dst.shape, -1))
        y_pred_pos = pred[:, 0:1]
        y_pred_neg = pred[:, 1:]
        optimistic_rank = (y_pred_neg > y_pred_pos).sum(dim=1)
        pessimistic_rank = (y_pred_neg >= y_pred_pos).sum(dim=1)
        ranking = 0.5 * (optimistic_rank + pessimistic_rank).float() + 1.0
        rr_sum += (1.0 / ranking).sum().item()
        hits10_sum += (ranking <= 10).float().sum().item()
        hits1_sum += (ranking <= 1).float().sum().item()
    return rr_sum, hits10_sum, hits1_sum, total


def eval_lp(args, device, distributed=False, rank=0, world_size=1):
    state, meta = load_checkpoint(args.checkpoint)
    graph, x_dict, edge_split = load_lp_data(args)
    modalities = split_modalities(args.modality)
    for modality in modalities:
        graph.ndata[modality] = x_dict[modality]
    graph = build_bidirected_graph(graph).to(device)

    input_dims = {m: x_dict[m].shape[1] for m in modalities}
    model = build_lp_model(args, input_dims, state).to(device)
    load_state(model, state)
    model.eval()
    parameter_stats = count_parameters(model)

    generator = torch.Generator().manual_seed(args.seed + 1000003)
    results = {}
    timer_start = start_timer(device, distributed)
    for split_name in ["valid", "test"]:
        split = edge_split[split_name]
        idx = sample_tensor(torch.arange(split["source_node"].numel()), args.eval_max_edges, generator)
        idx = idx[rank::world_size].contiguous()
        src = split["source_node"][idx]
        dst = split["target_node"][idx]
        neg_dst = split["target_node_neg"][idx]
        metric_fn = compute_lp_metric_sums_full if args.full_lp_inference else compute_lp_metric_sums_local
        rr_sum, hits10_sum, hits1_sum, total = metric_fn(model, graph, src, dst, neg_dst, device, args, modalities)
        stats = torch.tensor([rr_sum, hits10_sum, hits1_sum, total], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        denom = max(float(stats[3].item()), 1.0)
        prefix = "val" if split_name == "valid" else "test"
        results[f"{prefix}_mrr"] = float(stats[0].item() / denom)
        results[f"{prefix}_hits@10"] = float(stats[1].item() / denom)
        results[f"{prefix}_hits@1"] = float(stats[2].item() / denom)
        results[f"{prefix}_edges"] = int(stats[3].item())
    timing = add_throughput(stop_timer(timer_start, device, distributed), "lp", results)

    results.update(common_result_fields(args, meta))
    results["model_parameters"] = parameter_stats
    results["inference_timing"] = timing
    return results


@torch.no_grad()
def evaluate_nc_split(model, graph, labels, split_idx, split_name, device, args, modalities, generator, rank, world_size):
    idx = split_idx[split_name]
    if not args.full_nc_eval:
        idx = sample_tensor(idx, args.eval_max_nodes, generator)
    idx = idx[rank::world_size].contiguous()
    idx = idx.to(device)
    fanout = args.num_neighbors if args.eval_num_neighbors is None else args.eval_num_neighbors
    sampler = NeighborSampler([fanout] * args.num_layers, prefetch_node_feats=modalities)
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
    labels_device = labels.to(device)
    total_loss = 0.0
    total_nodes = 0
    classifier = getattr(model, "classifier", None)
    if classifier is None:
        classifier = getattr(getattr(model, "module", None), "classifier", None)
    num_classes = int(classifier.out_features) if classifier is not None else int(labels.max().item() + 1)
    conf = torch.zeros((num_classes, num_classes), dtype=torch.float64, device=device)
    for _, output_nodes, blocks in dataloader:
        x_batch = {m: blocks[0].srcdata[m].float() for m in modalities}
        logits = model(blocks, x_batch)
        batch_labels = labels_device[output_nodes]
        total_loss += F.cross_entropy(logits, batch_labels, reduction="sum").item()
        total_nodes += int(output_nodes.numel())
        pred = logits.argmax(dim=-1)
        conf += torch.bincount(
            batch_labels * num_classes + pred,
            minlength=num_classes * num_classes,
        ).reshape(num_classes, num_classes).to(torch.float64)
    return total_loss, total_nodes, conf


def metrics_from_confusion(conf):
    total = conf.sum().clamp_min(1.0)
    acc = conf.diag().sum() / total
    tp = conf.diag()
    fp = conf.sum(dim=0) - tp
    fn = conf.sum(dim=1) - tp
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    macro_f1 = (2.0 * precision * recall / (precision + recall).clamp_min(1e-12)).mean()
    return float(acc.item()), float(macro_f1.item())


def eval_nc(args, device, distributed=False, rank=0, world_size=1):
    state, meta = load_checkpoint(args.checkpoint)
    graph, x_dict, labels, split_idx, class_values = load_nc_data(args)
    modalities = split_modalities(args.modality)
    for modality in modalities:
        graph.ndata[modality] = x_dict[modality]
    graph = graph.to(device)

    input_dims = {m: x_dict[m].shape[1] for m in modalities}
    model = build_nc_model(args, input_dims, int(class_values.numel()), state).to(device)
    load_state(model, state)
    model.eval()
    parameter_stats = count_parameters(model)

    generator = torch.Generator().manual_seed(args.seed + 1000003)
    results = {}
    timer_start = start_timer(device, distributed)
    for split_name, prefix in [("val_idx", "val"), ("test_idx", "test")]:
        loss_sum, nodes, conf = evaluate_nc_split(
            model, graph, labels, split_idx, split_name, device, args, modalities, generator, rank, world_size
        )
        stats = torch.tensor([loss_sum, nodes], dtype=torch.float64, device=device)
        if distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            dist.all_reduce(conf, op=dist.ReduceOp.SUM)
        loss = float(stats[0].item() / max(stats[1].item(), 1.0))
        acc, macro_f1 = metrics_from_confusion(conf)
        results[f"{prefix}_loss"] = loss
        results[f"{prefix}_acc"] = acc
        results[f"{prefix}_macro_f1"] = macro_f1
        results[f"{prefix}_nodes"] = int(stats[1].item())
    timing = add_throughput(stop_timer(timer_start, device, distributed), "nc", results)

    results.update(common_result_fields(args, meta))
    results["model_parameters"] = parameter_stats
    results["inference_timing"] = timing
    return results


def common_result_fields(args, meta):
    return {
        "model_type": "lace-gnn",
        "task": args.task,
        "data_root": args.data_root,
        "checkpoint": args.checkpoint,
        "feat_name": args.feat_name,
        "modality": args.modality,
        "checkpoint_has_meta": bool(meta),
        "num_layers": args.num_layers,
        "hidden_dim": args.hidden_dim,
    }


def main():
    args = parse_args()
    distributed, rank, local_rank, world_size = init_distributed()
    if args.project_root is None:
        args.project_root = os.path.dirname(os.path.abspath(__file__))
    prepend_project_root(args.project_root)
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    if distributed:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.task == "lp":
        results = eval_lp(args, device, distributed, rank, world_size)
    else:
        results = eval_nc(args, device, distributed, rank, world_size)

    if is_main_process(rank):
        print(json.dumps(results, ensure_ascii=False, indent=2))
    if is_main_process(rank) and args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Saved metrics to {args.output_json}")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
