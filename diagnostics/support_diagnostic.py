import argparse
import json
import os
import time

import torch
import torch.nn.functional as F


def as_long_tensor(value):
    if torch.is_tensor(value):
        return value.long()
    return torch.tensor(value, dtype=torch.long)


def load_feat(root, feat_name):
    return torch.load(os.path.join(root, f"{feat_name}_feat.pt"), map_location="cpu").float()


def split_modalities(feat):
    half = feat.shape[1] // 2
    return feat[:, :half].contiguous(), feat[:, half:].contiguous()


def maybe_project_modalities(x_text, x_visual, proj_dim, seed):
    if proj_dim <= 0 or proj_dim >= x_text.shape[1]:
        return x_text, x_visual
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(x_text.shape[1], proj_dim, generator=generator, dtype=x_text.dtype)
    weight = weight / (proj_dim ** 0.5)
    return x_text @ weight, x_visual @ weight


def normalize_edges(src, dst, num_nodes, add_reverse=True, add_self_loop=True):
    src = src.long()
    dst = dst.long()
    if add_reverse:
        src, dst = torch.cat([src, dst]), torch.cat([dst, src])
    if add_self_loop:
        loops = torch.arange(num_nodes)
        src, dst = torch.cat([src, loops]), torch.cat([dst, loops])
    deg = torch.bincount(dst, minlength=num_nodes).clamp_min(1).float()
    return src, dst, deg


def build_mean_adj(src, dst, deg, num_nodes):
    values = (1.0 / deg[dst].float()).contiguous()
    indices = torch.stack([dst.long(), src.long()], dim=0)
    return torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes)).coalesce()


def propagate_mean(x, adj):
    return torch.sparse.mm(adj, x)


def load_lp(root, feat_name):
    feat = load_feat(root, feat_name)
    split = torch.load(os.path.join(root, "lp-edge-split.pt"), map_location="cpu")
    edge_split = {}
    for split_name, values in split.items():
        edge_split[split_name] = {
            key: value if torch.is_tensor(value) else torch.tensor(value)
            for key, value in values.items()
        }
    return feat, edge_split


def sample_lp_edges(split, max_edges, max_negs, seed):
    generator = torch.Generator().manual_seed(seed)
    total = split["source_node"].numel()
    if max_edges > 0 and total > max_edges:
        idx = torch.randperm(total, generator=generator)[:max_edges]
    else:
        idx = torch.arange(total)
    src = split["source_node"][idx].long()
    dst = split["target_node"][idx].long()
    neg = split["target_node_neg"][idx].long()
    if neg.ndim == 1:
        neg = neg[:, None]
    if max_negs > 0 and neg.shape[1] > max_negs:
        neg = neg[:, :max_negs]
    return idx.long(), src, dst, neg


def sample_nodes(nodes, max_nodes, seed):
    nodes = nodes.long()
    if max_nodes <= 0 or nodes.numel() <= max_nodes:
        return nodes
    generator = torch.Generator().manual_seed(seed)
    idx = torch.randperm(nodes.numel(), generator=generator)[:max_nodes]
    return nodes[idx]


@torch.no_grad()
def lp_ranking_metrics(x, src, dst, neg, batch_size):
    x = F.normalize(x, dim=1)
    pos_chunks = []
    neg_mean_chunks = []
    rr_chunks = []
    hits1_chunks = []
    hits5_chunks = []
    hits10_chunks = []
    rank_chunks = []
    total = src.numel()
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        s = src[start:end]
        d = dst[start:end]
        n = neg[start:end]
        h_src = x[s]
        pos = (h_src * x[d]).sum(dim=1)
        neg_scores = (h_src[:, None, :] * x[n]).sum(dim=2)
        optimistic_rank = (neg_scores > pos[:, None]).sum(dim=1)
        pessimistic_rank = (neg_scores >= pos[:, None]).sum(dim=1)
        rank = 0.5 * (optimistic_rank + pessimistic_rank).float() + 1.0
        pos_chunks.append(pos.cpu())
        neg_mean_chunks.append(neg_scores.mean(dim=1).cpu())
        rr_chunks.append((1.0 / rank).cpu())
        hits1_chunks.append((rank <= 1).float().cpu())
        hits5_chunks.append((rank <= 5).float().cpu())
        hits10_chunks.append((rank <= 10).float().cpu())
        rank_chunks.append(rank.cpu())
    pos = torch.cat(pos_chunks)
    neg_mean = torch.cat(neg_mean_chunks)
    rr = torch.cat(rr_chunks)
    hits1 = torch.cat(hits1_chunks)
    hits5 = torch.cat(hits5_chunks)
    hits10 = torch.cat(hits10_chunks)
    rank = torch.cat(rank_chunks)
    ndcg10 = torch.where(rank <= 10, 1.0 / torch.log2(rank + 1.0), torch.zeros_like(rank))
    return pos, neg_mean, rr, hits1, hits5, hits10, rank, ndcg10


def load_nc(root, feat_name):
    feat = load_feat(root, feat_name)
    edges = as_long_tensor(torch.load(os.path.join(root, "nc_edges-nodeid.pt"), map_location="cpu"))
    labels = as_long_tensor(torch.load(os.path.join(root, "labels-w-missing.pt"), map_location="cpu"))
    split = torch.load(os.path.join(root, "split.pt"), map_location="cpu")
    split = {key: as_long_tensor(value) for key, value in split.items()}
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"nc_edges-nodeid.pt must have shape [num_edges, 2], got {tuple(edges.shape)}")
    return feat, edges, labels, split


@torch.no_grad()
def nc_neighbor_ranking(x, edges, labels, eval_nodes, batch_size, add_reverse=True, top_k=10):
    num_nodes = x.shape[0]
    x = F.normalize(x, dim=1)
    src = edges[:, 0].long()
    dst = edges[:, 1].long()
    if add_reverse:
        src, dst = torch.cat([src, dst]), torch.cat([dst, src])

    eval_nodes = eval_nodes[labels[eval_nodes] >= 0]
    is_eval = torch.zeros(num_nodes, dtype=torch.bool)
    is_eval[eval_nodes] = True
    neighbor_scores = {int(node): [] for node in eval_nodes.tolist()}
    neighbor_same = {int(node): [] for node in eval_nodes.tolist()}

    total_edges = src.numel()
    for start in range(0, total_edges, batch_size):
        end = min(start + batch_size, total_edges)
        s0 = src[start:end]
        d0 = dst[start:end]
        valid = is_eval[s0] & (labels[s0] >= 0) & (labels[d0] >= 0)
        if not valid.any():
            continue
        s = s0[valid]
        d = d0[valid]
        sim = (x[s] * x[d]).sum(dim=1).cpu()
        same = (labels[s] == labels[d]).cpu()
        for node, score, is_same in zip(s.cpu().tolist(), sim.tolist(), same.tolist()):
            neighbor_scores[int(node)].append(score)
            neighbor_same[int(node)].append(bool(is_same))

    usable_nodes = []
    rr_values = []
    hit_values = []
    precision_values = []
    ndcg_values = []
    same_count_values = []
    diff_count_values = []
    same_mean_values = []
    diff_mean_values = []
    margin_values = []
    for node in eval_nodes.tolist():
        scores = neighbor_scores[int(node)]
        same_flags = neighbor_same[int(node)]
        if not scores:
            continue
        same_count = sum(same_flags)
        diff_count = len(same_flags) - same_count
        if same_count == 0 or diff_count == 0:
            continue
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        best_rank = None
        top_same = 0
        dcg = 0.0
        for rank, idx in enumerate(order, start=1):
            if rank <= top_k and same_flags[idx]:
                top_same += 1
                dcg += 1.0 / float(torch.log2(torch.tensor(rank + 1.0)).item())
            if same_flags[idx] and best_rank is None:
                best_rank = rank
        ideal_hits = min(int(same_count), int(top_k))
        idcg = sum(1.0 / float(torch.log2(torch.tensor(rank + 1.0)).item()) for rank in range(1, ideal_hits + 1))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        same_scores = [scores[i] for i, flag in enumerate(same_flags) if flag]
        diff_scores = [scores[i] for i, flag in enumerate(same_flags) if not flag]
        same_mean = sum(same_scores) / float(len(same_scores))
        diff_mean = sum(diff_scores) / float(len(diff_scores))
        usable_nodes.append(int(node))
        rr_values.append(1.0 / float(best_rank))
        hit_values.append(1.0 if best_rank <= top_k else 0.0)
        precision_values.append(float(top_same) / float(min(top_k, len(order))))
        ndcg_values.append(float(ndcg))
        same_count_values.append(float(same_count))
        diff_count_values.append(float(diff_count))
        same_mean_values.append(float(same_mean))
        diff_mean_values.append(float(diff_mean))
        margin_values.append(float(same_mean - diff_mean))

    usable = torch.tensor(usable_nodes, dtype=torch.long)
    rr = torch.tensor(rr_values, dtype=torch.float32)
    hits = torch.tensor(hit_values, dtype=torch.float32)
    precision = torch.tensor(precision_values, dtype=torch.float32)
    ndcg = torch.tensor(ndcg_values, dtype=torch.float32)
    same_counts = torch.tensor(same_count_values, dtype=torch.float32)
    diff_counts = torch.tensor(diff_count_values, dtype=torch.float32)
    same_mean = torch.tensor(same_mean_values, dtype=torch.float32)
    diff_mean = torch.tensor(diff_mean_values, dtype=torch.float32)
    margin = torch.tensor(margin_values, dtype=torch.float32)
    counts = {
        "eval_nodes": int(eval_nodes.numel()),
        "usable_nodes": int(usable.numel()),
        "dropped_nodes": int(eval_nodes.numel() - usable.numel()),
    }
    return usable, rr, hits, precision, ndcg, same_counts, diff_counts, same_mean, diff_mean, margin, counts


def safe_corr(a, b):
    a = a.float()
    b = b.float()
    if a.numel() < 2:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = a.norm() * b.norm()
    if denom.item() == 0:
        return 0.0
    return float((a * b).sum().item() / denom.item())


def quantile_value(x, q):
    if x.numel() == 0:
        return 0.0
    return float(torch.quantile(x.float(), q).item())


def summarize_support(text_score, visual_score, text_supported=None, visual_supported=None, text_primary=None, visual_primary=None, prefix=""):
    if text_supported is None:
        text_supported = text_score > 0
    if visual_supported is None:
        visual_supported = visual_score > 0
    both_supported = text_supported & visual_supported
    text_only = text_supported & ~visual_supported
    visual_only = visual_supported & ~text_supported
    both_unsupported = ~text_supported & ~visual_supported
    text_win = text_score > visual_score
    visual_win = visual_score > text_score
    ties = ~(text_win | visual_win)
    gap = text_score - visual_score
    abs_gap = gap.abs()
    total = max(int(text_score.numel()), 1)

    out = {
        f"{prefix}total": int(text_score.numel()),
        f"{prefix}text_score_mean": float(text_score.mean().item()) if text_score.numel() else 0.0,
        f"{prefix}visual_score_mean": float(visual_score.mean().item()) if visual_score.numel() else 0.0,
        f"{prefix}score_gap_mean": float(gap.mean().item()) if gap.numel() else 0.0,
        f"{prefix}abs_gap_mean": float(abs_gap.mean().item()) if abs_gap.numel() else 0.0,
        f"{prefix}abs_gap_q50": quantile_value(abs_gap, 0.50),
        f"{prefix}abs_gap_q75": quantile_value(abs_gap, 0.75),
        f"{prefix}abs_gap_q90": quantile_value(abs_gap, 0.90),
        f"{prefix}score_corr": safe_corr(text_score, visual_score),
        f"{prefix}both_supported_count": int(both_supported.sum().item()),
        f"{prefix}text_only_count": int(text_only.sum().item()),
        f"{prefix}visual_only_count": int(visual_only.sum().item()),
        f"{prefix}both_unsupported_count": int(both_unsupported.sum().item()),
        f"{prefix}text_win_count": int(text_win.sum().item()),
        f"{prefix}visual_win_count": int(visual_win.sum().item()),
        f"{prefix}tie_count": int(ties.sum().item()),
        f"{prefix}both_supported_rate": float(both_supported.float().mean().item()) if total else 0.0,
        f"{prefix}text_only_rate": float(text_only.float().mean().item()) if total else 0.0,
        f"{prefix}visual_only_rate": float(visual_only.float().mean().item()) if total else 0.0,
        f"{prefix}both_unsupported_rate": float(both_unsupported.float().mean().item()) if total else 0.0,
        f"{prefix}text_win_rate": float(text_win.float().mean().item()) if total else 0.0,
        f"{prefix}visual_win_rate": float(visual_win.float().mean().item()) if total else 0.0,
    }
    if text_primary is not None and visual_primary is not None:
        out.update({
            f"{prefix}text_primary_mean": float(text_primary.mean().item()) if text_primary.numel() else 0.0,
            f"{prefix}visual_primary_mean": float(visual_primary.mean().item()) if visual_primary.numel() else 0.0,
            f"{prefix}primary_corr": safe_corr(text_primary, visual_primary),
        })
    return out


def summarize_ndcg_groups(text_score, visual_score, delta=0.05, prefix=""):
    gap = text_score - visual_score
    text_better = gap > delta
    visual_better = gap < -delta
    comparable = ~(text_better | visual_better)
    total = max(int(text_score.numel()), 1)
    return {
        f"{prefix}ndcg_delta": float(delta),
        f"{prefix}text_better_count": int(text_better.sum().item()),
        f"{prefix}visual_better_count": int(visual_better.sum().item()),
        f"{prefix}comparable_count": int(comparable.sum().item()),
        f"{prefix}text_better_rate": float(text_better.float().mean().item()) if total else 0.0,
        f"{prefix}visual_better_rate": float(visual_better.float().mean().item()) if total else 0.0,
        f"{prefix}comparable_rate": float(comparable.float().mean().item()) if total else 0.0,
    }


def summarize_hit_groups(text_hit, visual_hit, prefix="hit5_"):
    text_hit = text_hit.bool()
    visual_hit = visual_hit.bool()
    text_only = text_hit & ~visual_hit
    visual_only = visual_hit & ~text_hit
    both = text_hit & visual_hit
    neither = ~text_hit & ~visual_hit
    total = max(int(text_hit.numel()), 1)
    return {
        f"{prefix}text_only_count": int(text_only.sum().item()),
        f"{prefix}visual_only_count": int(visual_only.sum().item()),
        f"{prefix}both_count": int(both.sum().item()),
        f"{prefix}neither_count": int(neither.sum().item()),
        f"{prefix}text_only_rate": float(text_only.float().mean().item()) if total else 0.0,
        f"{prefix}visual_only_rate": float(visual_only.float().mean().item()) if total else 0.0,
        f"{prefix}both_rate": float(both.float().mean().item()) if total else 0.0,
        f"{prefix}neither_rate": float(neither.float().mean().item()) if total else 0.0,
    }


def build_hit_groups(text_hit, visual_hit, prefix="hit5_"):
    text_hit = text_hit.bool()
    visual_hit = visual_hit.bool()
    return {
        f"{prefix}text_only": torch.nonzero(text_hit & ~visual_hit, as_tuple=False).view(-1).long(),
        f"{prefix}visual_only": torch.nonzero(visual_hit & ~text_hit, as_tuple=False).view(-1).long(),
        f"{prefix}both": torch.nonzero(text_hit & visual_hit, as_tuple=False).view(-1).long(),
        f"{prefix}neither": torch.nonzero(~text_hit & ~visual_hit, as_tuple=False).view(-1).long(),
    }


def build_groups(text_score, visual_score, text_supported=None, visual_supported=None, delta=0.05):
    if text_supported is None:
        text_supported = text_score > 0
    if visual_supported is None:
        visual_supported = visual_score > 0
    gap = text_score - visual_score
    text_better = gap > delta
    visual_better = gap < -delta
    comparable = ~(text_better | visual_better)
    high_disagreement_threshold = torch.quantile(gap.abs().float(), 0.90) if gap.numel() else torch.tensor(0.0)
    return {
        "text_better": torch.nonzero(text_better, as_tuple=False).view(-1).long(),
        "visual_better": torch.nonzero(visual_better, as_tuple=False).view(-1).long(),
        "comparable": torch.nonzero(comparable, as_tuple=False).view(-1).long(),
        "both_supported": torch.nonzero(text_supported & visual_supported, as_tuple=False).view(-1).long(),
        "text_only": torch.nonzero(text_supported & ~visual_supported, as_tuple=False).view(-1).long(),
        "visual_only": torch.nonzero(visual_supported & ~text_supported, as_tuple=False).view(-1).long(),
        "both_unsupported": torch.nonzero(~text_supported & ~visual_supported, as_tuple=False).view(-1).long(),
        "text_win": torch.nonzero(gap > 0, as_tuple=False).view(-1).long(),
        "visual_win": torch.nonzero(gap < 0, as_tuple=False).view(-1).long(),
        "high_disagreement_q90": torch.nonzero(gap.abs() >= high_disagreement_threshold, as_tuple=False).view(-1).long(),
    }


def summarize_high_disagreement(text_score, visual_score):
    if text_score.numel() == 0:
        return {
            "high_disagreement_q90_threshold": 0.0,
            "high_disagreement_q90_count": 0,
            "high_disagreement_q90_rate": 0.0,
            "high_disagreement_q90_text_score_mean": 0.0,
            "high_disagreement_q90_visual_score_mean": 0.0,
            "high_disagreement_q90_abs_gap_mean": 0.0,
        }
    gap = text_score - visual_score
    abs_gap = gap.abs()
    threshold = torch.quantile(abs_gap.float(), 0.90)
    mask = abs_gap >= threshold
    return {
        "high_disagreement_q90_threshold": float(threshold.item()),
        "high_disagreement_q90_count": int(mask.sum().item()),
        "high_disagreement_q90_rate": float(mask.float().mean().item()),
        "high_disagreement_q90_text_score_mean": float(text_score[mask].mean().item()),
        "high_disagreement_q90_visual_score_mean": float(visual_score[mask].mean().item()),
        "high_disagreement_q90_abs_gap_mean": float(abs_gap[mask].mean().item()),
    }


def run_lp(args):
    t0 = time.time()
    feat, edge_split = load_lp(args.data_root, args.feat_name)
    num_nodes = feat.shape[0]
    x_text, x_visual = split_modalities(feat)
    del feat
    x_text, x_visual = maybe_project_modalities(x_text, x_visual, args.proj_dim, args.seed + 1009)

    train = edge_split["train"]
    prop_src, prop_dst, prop_deg = normalize_edges(
        train["source_node"],
        train["target_node"],
        num_nodes,
        add_reverse=not args.directed,
        add_self_loop=not args.no_self_loop,
    )
    prop_adj = build_mean_adj(prop_src, prop_dst, prop_deg, num_nodes)
    eval_split = edge_split[args.eval_split]
    eval_idx, src, dst, neg = sample_lp_edges(eval_split, args.max_edges, args.max_negs, args.seed + 17)

    rows = []
    group_payload = {
        "task": "lp",
        "data_root": args.data_root,
        "feat_name": args.feat_name,
        "eval_split": args.eval_split,
        "eval_idx": eval_idx,
        "source_node": src,
        "target_node": dst,
        "target_node_neg": neg,
        "layers": {},
    }
    for k in range(args.max_k + 1):
        text_pos, text_neg, text_rr, text_hits1, text_hits5, text_hits10, text_rank, text_ndcg10 = lp_ranking_metrics(x_text, src, dst, neg, args.batch_size)
        visual_pos, visual_neg, visual_rr, visual_hits1, visual_hits5, visual_hits10, visual_rank, visual_ndcg10 = lp_ranking_metrics(x_visual, src, dst, neg, args.batch_size)
        text_margin = text_pos - text_neg
        visual_margin = visual_pos - visual_neg
        row = {"k": k}
        row.update(summarize_support(text_margin, visual_margin, text_margin > 0, visual_margin > 0, text_pos, visual_pos))
        row.update(summarize_ndcg_groups(text_ndcg10, visual_ndcg10, args.ndcg_delta))
        row.update(summarize_hit_groups(text_hits5, visual_hits5, "hit5_"))
        row.update(summarize_high_disagreement(text_margin, visual_margin))
        row.update({
            "support_metric": "positive-negative score gap > 0",
            "score_metric": "positive-negative score gap",
            "text_margin_mean": float(text_margin.mean().item()),
            "visual_margin_mean": float(visual_margin.mean().item()),
            "text_pos_sim_mean": float(text_pos.mean().item()),
            "visual_pos_sim_mean": float(visual_pos.mean().item()),
            "text_ndcg@10": float(text_ndcg10.mean().item()),
            "visual_ndcg@10": float(visual_ndcg10.mean().item()),
            "text_mrr": float(text_rr.mean().item()),
            "visual_mrr": float(visual_rr.mean().item()),
            "text_hits@1": float(text_hits1.mean().item()),
            "visual_hits@1": float(visual_hits1.mean().item()),
            "text_hits@5": float(text_hits5.mean().item()),
            "visual_hits@5": float(visual_hits5.mean().item()),
            "text_hits@10": float(text_hits10.mean().item()),
            "visual_hits@10": float(visual_hits10.mean().item()),
            "text_mean_rank": float(text_rank.mean().item()),
            "visual_mean_rank": float(visual_rank.mean().item()),
            "text_neg_sim_mean": float(text_neg.mean().item()),
            "visual_neg_sim_mean": float(visual_neg.mean().item()),
            "eval_edges": int(src.numel()),
            "negatives_per_edge": int(neg.shape[1]),
        })
        rows.append(row)
        if k >= args.groups_min_k:
            group_payload["layers"][k] = {
            "text_pos": text_pos,
            "visual_pos": visual_pos,
            "text_neg_mean": text_neg,
            "visual_neg_mean": visual_neg,
            "text_margin": text_margin,
            "visual_margin": visual_margin,
            "text_rr": text_rr,
            "visual_rr": visual_rr,
            "text_hits@1": text_hits1,
            "visual_hits@1": visual_hits1,
            "text_hits@5": text_hits5,
            "visual_hits@5": visual_hits5,
            "text_hits@10": text_hits10,
            "visual_hits@10": visual_hits10,
            "text_rank": text_rank,
            "visual_rank": visual_rank,
            "text_ndcg@10": text_ndcg10,
            "visual_ndcg@10": visual_ndcg10,
            "groups": {
                **build_groups(text_margin, visual_margin, text_margin > 0, visual_margin > 0, args.margin_delta),
                **build_hit_groups(text_hits5, visual_hits5, "hit5_"),
            },
        }
        print(
            f"k={k} both={row['both_supported_rate']:.3f} text_only={row['text_only_rate']:.3f} "
            f"visual_only={row['visual_only_rate']:.3f} text_win={row['text_win_rate']:.3f} "
            f"visual_win={row['visual_win_rate']:.3f} corr={row['score_corr']:.3f}",
            flush=True,
        )
        if k < args.max_k:
            x_text = propagate_mean(x_text, prop_adj)
            x_visual = propagate_mean(x_visual, prop_adj)

    result = {
        "task": "lp",
        "data_root": args.data_root,
        "feat_name": args.feat_name,
        "eval_split": args.eval_split,
        "max_k": args.max_k,
        "max_edges": args.max_edges,
        "max_negs": args.max_negs,
        "proj_dim": args.proj_dim,
        "margin_delta": args.margin_delta,
        "groups_min_k": args.groups_min_k,
        "elapsed_sec": time.time() - t0,
        "rows": rows,
    }
    write_outputs(args, result, group_payload)
    return result


def run_nc(args):
    t0 = time.time()
    feat, edges, labels, split = load_nc(args.data_root, args.feat_name)
    num_nodes = feat.shape[0]
    x_text, x_visual = split_modalities(feat)
    del feat
    x_text, x_visual = maybe_project_modalities(x_text, x_visual, args.proj_dim, args.seed + 1009)
    split_key = f"{args.eval_split}_idx"
    if split_key not in split:
        raise KeyError(f"{split_key} not found in split.pt; available keys: {list(split)}")
    eval_nodes = sample_nodes(split[split_key], args.max_nodes, args.seed + 23)

    prop_src, prop_dst, prop_deg = normalize_edges(
        edges[:, 0],
        edges[:, 1],
        num_nodes,
        add_reverse=not args.directed,
        add_self_loop=not args.no_self_loop,
    )
    prop_adj = build_mean_adj(prop_src, prop_dst, prop_deg, num_nodes)

    rows = []
    group_payload = {
        "task": "nc",
        "data_root": args.data_root,
        "feat_name": args.feat_name,
        "eval_split": args.eval_split,
        "layers": {},
    }
    for k in range(args.max_k + 1):
        text_nodes, text_rr, text_hits10, text_precision10, text_ndcg10, text_same_count, text_diff_count, text_same_mean, text_diff_mean, text_margin, text_counts = nc_neighbor_ranking(
            x_text, edges, labels, eval_nodes, args.edge_batch_size, add_reverse=not args.directed, top_k=args.nc_top_k
        )
        visual_nodes, visual_rr, visual_hits10, visual_precision10, visual_ndcg10, visual_same_count, visual_diff_count, visual_same_mean, visual_diff_mean, visual_margin, visual_counts = nc_neighbor_ranking(
            x_visual, edges, labels, eval_nodes, args.edge_batch_size, add_reverse=not args.directed, top_k=args.nc_top_k
        )
        if not torch.equal(text_nodes, visual_nodes):
            raise RuntimeError("Text and visual usable node sets differ unexpectedly.")
        row = {"k": k}
        row.update(summarize_support(text_margin, visual_margin, text_margin > 0, visual_margin > 0, text_same_mean, visual_same_mean))
        row.update(summarize_ndcg_groups(text_ndcg10, visual_ndcg10, args.ndcg_delta))
        row.update(summarize_hit_groups(text_hits10, visual_hits10, f"hit{args.nc_top_k}_"))
        row.update(summarize_high_disagreement(text_margin, visual_margin))
        row.update({
            "eval_nodes": text_counts["eval_nodes"],
            "usable_nodes": text_counts["usable_nodes"],
            "dropped_nodes": text_counts["dropped_nodes"],
            "support_metric": "same-different neighbor score gap > 0",
            "score_metric": "same-different neighbor score gap",
            "text_margin_mean": float(text_margin.mean().item()) if text_margin.numel() else 0.0,
            "visual_margin_mean": float(visual_margin.mean().item()) if visual_margin.numel() else 0.0,
            "text_same_sim_mean": float(text_same_mean.mean().item()) if text_same_mean.numel() else 0.0,
            "visual_same_sim_mean": float(visual_same_mean.mean().item()) if visual_same_mean.numel() else 0.0,
            "text_diff_sim_mean": float(text_diff_mean.mean().item()) if text_diff_mean.numel() else 0.0,
            "visual_diff_sim_mean": float(visual_diff_mean.mean().item()) if visual_diff_mean.numel() else 0.0,
            f"text_ndcg@{args.nc_top_k}": float(text_ndcg10.mean().item()) if text_ndcg10.numel() else 0.0,
            f"visual_ndcg@{args.nc_top_k}": float(visual_ndcg10.mean().item()) if visual_ndcg10.numel() else 0.0,
            "text_mrr": float(text_rr.mean().item()) if text_rr.numel() else 0.0,
            "visual_mrr": float(visual_rr.mean().item()) if visual_rr.numel() else 0.0,
            f"text_hits@{args.nc_top_k}": float(text_hits10.mean().item()) if text_hits10.numel() else 0.0,
            f"visual_hits@{args.nc_top_k}": float(visual_hits10.mean().item()) if visual_hits10.numel() else 0.0,
            f"text_precision@{args.nc_top_k}": float(text_precision10.mean().item()) if text_precision10.numel() else 0.0,
            f"visual_precision@{args.nc_top_k}": float(visual_precision10.mean().item()) if visual_precision10.numel() else 0.0,
            "text_same_neighbor_count_mean": float(text_same_count.mean().item()) if text_same_count.numel() else 0.0,
            "text_diff_neighbor_count_mean": float(text_diff_count.mean().item()) if text_diff_count.numel() else 0.0,
            "visual_same_neighbor_count_mean": float(visual_same_count.mean().item()) if visual_same_count.numel() else 0.0,
            "visual_diff_neighbor_count_mean": float(visual_diff_count.mean().item()) if visual_diff_count.numel() else 0.0,
        })
        rows.append(row)
        if k >= args.groups_min_k:
            group_payload["layers"][k] = {
            "eval_nodes": text_nodes,
            "text_rr": text_rr,
            "visual_rr": visual_rr,
            f"text_hits@{args.nc_top_k}": text_hits10,
            f"visual_hits@{args.nc_top_k}": visual_hits10,
            f"text_precision@{args.nc_top_k}": text_precision10,
            f"visual_precision@{args.nc_top_k}": visual_precision10,
            f"text_ndcg@{args.nc_top_k}": text_ndcg10,
            f"visual_ndcg@{args.nc_top_k}": visual_ndcg10,
            "text_same_mean": text_same_mean,
            "visual_same_mean": visual_same_mean,
            "text_diff_mean": text_diff_mean,
            "visual_diff_mean": visual_diff_mean,
            "text_margin": text_margin,
            "visual_margin": visual_margin,
            "groups": {
                **build_groups(text_margin, visual_margin, text_margin > 0, visual_margin > 0, args.margin_delta),
                **build_hit_groups(text_hits10, visual_hits10, f"hit{args.nc_top_k}_"),
            },
        }
        print(
            f"k={k} usable={row['usable_nodes']} both={row['both_supported_rate']:.3f} "
            f"text_only={row['text_only_rate']:.3f} visual_only={row['visual_only_rate']:.3f} "
            f"text_win={row['text_win_rate']:.3f} visual_win={row['visual_win_rate']:.3f} "
            f"corr={row['score_corr']:.3f}",
            flush=True,
        )
        if k < args.max_k:
            x_text = propagate_mean(x_text, prop_adj)
            x_visual = propagate_mean(x_visual, prop_adj)

    result = {
        "task": "nc",
        "data_root": args.data_root,
        "feat_name": args.feat_name,
        "eval_split": args.eval_split,
        "max_k": args.max_k,
        "max_nodes": args.max_nodes,
        "proj_dim": args.proj_dim,
        "margin_delta": args.margin_delta,
        "groups_min_k": args.groups_min_k,
        "elapsed_sec": time.time() - t0,
        "rows": rows,
    }
    write_outputs(args, result, group_payload)
    return result


def write_outputs(args, result, group_payload):
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    if args.groups_output:
        os.makedirs(os.path.dirname(args.groups_output) or ".", exist_ok=True)
        torch.save(group_payload, args.groups_output)


def main():
    parser = argparse.ArgumentParser(
        description="Cross-modal neighbor agreement/disagreement diagnostics for multimodal graphs."
    )
    parser.add_argument("--task", choices=["lp", "nc"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--feat_name", default="clip")
    parser.add_argument("--eval_split", default="test", choices=["valid", "test"])
    parser.add_argument("--max_k", type=int, default=3)
    parser.add_argument("--max_edges", type=int, default=50000)
    parser.add_argument("--max_negs", type=int, default=50)
    parser.add_argument("--max_nodes", type=int, default=0, help="Maximum NC eval nodes before dropping nodes without same/diff neighbors; <=0 means all.")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size for LP edge scoring.")
    parser.add_argument("--edge_batch_size", type=int, default=200000, help="Batch size for NC graph-edge scoring.")
    parser.add_argument("--nc_top_k", type=int, default=10, help="Top-K threshold for NC neighbor Hits@K support.")
    parser.add_argument("--ndcg_delta", type=float, default=0.05, help="Minimum NDCG gap for Text better / Visual better grouping.")
    parser.add_argument("--margin_delta", type=float, default=0.0, help="Minimum score-gap difference for text_better / visual_better groups; support groups still use margin > 0.")
    parser.add_argument("--groups_min_k", type=int, default=0, help="Only save group indices for layers with k >= this value; JSON summaries still include all k.")
    parser.add_argument("--proj_dim", type=int, default=0, help="Optional shared random projection dimension before diagnostics.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--directed", action="store_true")
    parser.add_argument("--no_self_loop", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--groups_output", default="")
    args = parser.parse_args()
    if args.task == "lp":
        run_lp(args)
    else:
        run_nc(args)


if __name__ == "__main__":
    main()
