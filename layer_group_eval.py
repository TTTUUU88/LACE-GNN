#!/usr/bin/env python3
"""Final task evaluation on fixed model-independent trajectory groups."""

import argparse
import json
import os

import torch
import torch.distributed as dist

import eval_task as task_eval


MODEL_TYPE = "mmgnn"
GROUP_NAMES = ("stable_0", "one_transition_1", "multi_transition_2plus")


def init_runtime_device(args):
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        args.distributed, args.rank, args.world_size = False, 0, 1
        return torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.distributed = True
    args.rank, args.world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return torch.device("cuda", local_rank)


def gather_shards(piece, args):
    if not args.distributed:
        return [piece]
    gathered = [None] * args.world_size
    dist.all_gather_object(gathered, piece)
    return gathered


def restore_vector(pieces, key, total):
    result = torch.empty(total, dtype=pieces[0][key].dtype)
    for piece in pieces:
        result[piece["positions"].long()] = piece[key]
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Trajectory-group final task evaluation for MMGNN.")
    parser.add_argument("--task", choices=["lp", "nc"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--groups_pt", required=True)
    parser.add_argument("--project_root", default=None)
    parser.add_argument("--feat_name", default="clip")
    parser.add_argument("--modality", default="concat", choices=["text", "visual", "concat"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_neighbors", type=int, default=15)
    parser.add_argument("--eval_num_neighbors", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=4096)
    parser.add_argument("--eval_edge_batch_size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--decoder", choices=["dot", "mlp"], default="mlp")
    parser.add_argument("--gate_hidden", type=int, default=128)
    parser.add_argument("--fs_hidden", type=int, default=256)
    parser.add_argument("--output_json", default="")
    return parser.parse_args()


def load_groups(path, task):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"schema_version", "task", "sample_ids", "group_indices", "group_id", "num_transitions"}
    missing = required.difference(payload)
    if missing or payload.get("task") != task:
        raise ValueError(f"{path} is not a {task} trajectory-group payload; missing={sorted(missing)}")
    groups = payload["group_indices"]
    if tuple(groups) != GROUP_NAMES:
        raise ValueError(f"Unexpected group names: {tuple(groups)}")
    if sum(index.numel() for index in groups.values()) != payload["sample_ids"].numel():
        raise ValueError("Trajectory groups do not partition the saved samples.")
    return payload


@torch.no_grad()
def lp_query_metrics(model, graph, src, dst, neg, device, args, modalities):
    rr, hit10, hit1 = [], [], []
    for start in range(0, src.numel(), args.eval_edge_batch_size):
        end = min(start + args.eval_edge_batch_size, src.numel())
        src_batch, dst_batch, neg_batch = src[start:end].to(device), dst[start:end].to(device), neg[start:end].to(device)
        all_dst = torch.cat([dst_batch[:, None], neg_batch], dim=1)
        nodes = torch.unique(torch.cat([src_batch, all_dst.reshape(-1)]), sorted=True)
        emb = task_eval.encode_output_nodes(model, graph, nodes, device, args, modalities)
        h_src = emb[torch.searchsorted(nodes, src_batch)]
        h_dst = emb[torch.searchsorted(nodes, all_dst.reshape(-1))].view(*all_dst.shape, -1)
        scores = task_eval.decode_pair_scores(model, h_src[:, None, :].expand_as(h_dst).reshape(-1, h_dst.shape[-1]), h_dst.reshape(-1, h_dst.shape[-1])).view_as(all_dst)
        pos, neg_scores = scores[:, 0], scores[:, 1:]
        rank = 0.5 * ((neg_scores > pos[:, None]).sum(1) + (neg_scores >= pos[:, None]).sum(1)).float() + 1.0
        rr.append((1.0 / rank).cpu())
        hit10.append((rank <= 10).float().cpu())
        hit1.append((rank <= 1).float().cpu())
    return torch.cat(rr), torch.cat(hit10), torch.cat(hit1)


def binary_auc(scores, labels):
    labels = labels.bool()
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = torch.argsort(scores)
    sorted_scores, sorted_labels = scores[order], labels[order]
    ranks = torch.empty(scores.numel(), dtype=torch.float64)
    start = 0
    while start < scores.numel():
        end = start + 1
        while end < scores.numel() and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[start:end] = (start + 1 + end) / 2.0
        start = end
    return float(((ranks[sorted_labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives)).item())


def macro_f1(pred, labels, num_classes):
    values = []
    for cls in range(num_classes):
        tp = ((pred == cls) & (labels == cls)).sum().float()
        fp = ((pred == cls) & (labels != cls)).sum().float()
        fn = ((pred != cls) & (labels == cls)).sum().float()
        denominator = 2 * tp + fp + fn
        if denominator > 0:
            values.append((2 * tp / denominator).item())
    return float(sum(values) / len(values)) if values else 0.0


@torch.no_grad()
def nc_logits(model, graph, nodes, device, args, modalities):
    embedding = task_eval.encode_output_nodes(model, graph, nodes.to(device), device, args, modalities)
    classifier = getattr(model, "classifier", None)
    if classifier is None:
        classifier = getattr(model, "head", None)
    if classifier is None:
        raise AttributeError("The loaded NC model has no classifier/head for final task scoring.")
    return classifier(embedding).cpu()


def run_lp(args, device):
    payload = load_groups(args.groups_pt, "lp")
    state, meta = task_eval.load_checkpoint(args.checkpoint)
    graph, x_dict, edge_split = task_eval.load_lp_data(args)
    modalities = task_eval.split_modalities(args.modality)
    for m in modalities:
        graph.ndata[m] = x_dict[m]
    graph = task_eval.build_bidirected_graph(graph).to(device)
    model = task_eval.build_lp_model(args, {m: x_dict[m].shape[1] for m in modalities}, state).to(device)
    task_eval.load_state(model, state)
    model.eval()
    split = edge_split[payload.get("eval_split", "test")]
    positions = torch.arange(payload["sample_ids"].numel())[args.rank::args.world_size]
    idx = payload["sample_ids"].long()[positions]
    rr, hit10, hit1 = lp_query_metrics(model, graph, split["source_node"][idx], split["target_node"][idx], split["target_node_neg"][idx], device, args, modalities)
    pieces = gather_shards({"positions": positions, "rr": rr, "hit10": hit10, "hit1": hit1}, args)
    if args.rank != 0:
        return None
    total = payload["sample_ids"].numel()
    rr, hit10, hit1 = restore_vector(pieces, "rr", total), restore_vector(pieces, "hit10", total), restore_vector(pieces, "hit1", total)
    groups = {name: {"count": int(index.numel()), "mrr": float(rr[index].mean()), "hits@10": float(hit10[index].mean()), "hits@1": float(hit1[index].mean())} for name, index in payload["group_indices"].items()}
    return {"model": MODEL_TYPE, "task": "lp", "checkpoint": args.checkpoint, "groups_pt": args.groups_pt, "eval_protocol": "rank-sharded native decoder evaluation", "groups": groups, "checkpoint_has_meta": bool(meta), "world_size": args.world_size}


def run_nc(args, device):
    payload = load_groups(args.groups_pt, "nc")
    state, meta = task_eval.load_checkpoint(args.checkpoint)
    graph, x_dict, labels, _split, class_values = task_eval.load_nc_data(args)
    modalities = task_eval.split_modalities(args.modality)
    for m in modalities:
        graph.ndata[m] = x_dict[m]
    graph = graph.to(device)
    model = task_eval.build_nc_model(args, {m: x_dict[m].shape[1] for m in modalities}, int(class_values.numel()), state).to(device)
    task_eval.load_state(model, state)
    model.eval()
    positions = torch.arange(payload["sample_ids"].numel())[args.rank::args.world_size]
    nodes = payload["sample_ids"].long()[positions]
    logits, y = nc_logits(model, graph, nodes, device, args, modalities), labels[nodes].cpu()
    pieces = gather_shards({"positions": positions, "pred": logits.argmax(dim=1), "labels": y}, args)
    if args.rank != 0:
        return None
    total = payload["sample_ids"].numel()
    pred, y = restore_vector(pieces, "pred", total), restore_vector(pieces, "labels", total)
    groups = {name: {"count": int(index.numel()), "accuracy": float((pred[index] == y[index]).float().mean()), "macro_f1": macro_f1(pred[index], y[index], int(class_values.numel()))} for name, index in payload["group_indices"].items()}
    return {"model": MODEL_TYPE, "task": "nc", "checkpoint": args.checkpoint, "groups_pt": args.groups_pt, "eval_protocol": "rank-sharded native classification evaluation", "groups": groups, "checkpoint_has_meta": bool(meta), "world_size": args.world_size}


def main():
    args = parse_args()
    if args.project_root is None:
        args.project_root = os.path.dirname(os.path.abspath(__file__))
    task_eval.prepend_project_root(args.project_root)
    task_eval.set_seed(args.seed)
    device = init_runtime_device(args)
    result = run_lp(args, device) if args.task == "lp" else run_nc(args, device)
    if args.rank == 0:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.rank == 0 and args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    if args.distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
