import os
import random
import numpy as np
import torch
import torch.nn.functional as F
import dgl
from dgl.dataloading import (
    DataLoader,
    NeighborSampler,
    as_edge_prediction_sampler,
    negative_sampler,
)

from arguments_lp import get_args
from data_lp import load_lp_dataset
from model_multibranch_lp import TeacherMMGNNMultiBranchLP


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_bidirected_with_reverse_mapping(g):
    """
    Keep this implementation consistent with the current SAGE LP codebase.
    """
    g_simple, mapping = dgl.to_simple(
        dgl.add_reverse_edges(g),
        return_counts="count",
        writeback_mapping=True,
    )
    c = g_simple.edata["count"]
    num_edges = g.num_edges()

    mapping_offset = torch.zeros(g_simple.num_edges() + 1, dtype=g_simple.idtype)
    mapping_offset[1:] = c.cumsum(0)

    idx = mapping.argsort()
    idx_uniq = idx[mapping_offset[:-1]]
    reverse_idx = torch.where(idx_uniq >= num_edges, idx_uniq - num_edges, idx_uniq + num_edges)
    reverse_mapping = mapping[reverse_idx]

    src1, dst1 = g_simple.edges()
    src2, dst2 = g_simple.find_edges(reverse_mapping)
    assert torch.equal(src1, dst2)
    assert torch.equal(src2, dst1)

    return g_simple, reverse_mapping


@torch.no_grad()
def compute_mrr(model, node_emb, src, dst, neg_dst, device, batch_size=512):
    rr = torch.zeros(src.shape[0])
    hits_at_10 = torch.zeros(src.shape[0])
    hits_at_1 = torch.zeros(src.shape[0])

    node_emb = node_emb.to(device)
    src = src.to(device)
    dst = dst.to(device)
    neg_dst = neg_dst.to(device)

    for start in range(0, src.shape[0], batch_size):
        end = min(start + batch_size, src.shape[0])

        all_dst = torch.cat([dst[start:end, None], neg_dst[start:end]], dim=1)

        h_src = node_emb[src[start:end]][:, None, :]
        h_dst = node_emb[all_dst.reshape(-1)].view(*all_dst.shape, -1)

        if model.decoder_type == "mlp":
            pred = model.predictor(h_src * h_dst).squeeze(-1)
        elif model.decoder_type == "dot":
            pred = (h_src * h_dst).sum(dim=-1)
        else:
            raise ValueError(f"Unknown decoder type: {model.decoder_type}")

        y_pred_pos = pred[:, 0]
        y_pred_neg = pred[:, 1:]
        y_pred_pos = y_pred_pos.view(-1, 1)

        optimistic_rank = (y_pred_neg > y_pred_pos).sum(dim=1)
        pessimistic_rank = (y_pred_neg >= y_pred_pos).sum(dim=1)
        ranking_list = 0.5 * (optimistic_rank + pessimistic_rank).float() + 1.0

        hits_at_10[start:end] = (ranking_list <= 10).float().cpu()
        hits_at_1[start:end] = (ranking_list <= 1).float().cpu()
        rr[start:end] = (1.0 / ranking_list).float().cpu()

    mrr = rr.mean().item()
    hits10 = hits_at_10.mean().item()
    hits1 = hits_at_1.mean().item()

    return mrr, hits10, hits1


def train_one_run(args, device, g, reverse_eids, seed_edges, model, edge_split, modalities):
    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    sampler = NeighborSampler(
        [args.num_neighbors] * args.num_layers,
        prefetch_node_feats=list(modalities),
    )

    sampler = as_edge_prediction_sampler(
        sampler,
        exclude="reverse_id",
        reverse_eids=reverse_eids,
        negative_sampler=negative_sampler.Uniform(args.neg_ratio),
    )

    dataloader = DataLoader(
        g,
        seed_edges,
        sampler,
        device=device,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val_mrr = -1.0
    best_test_metrics = None
    best_state = None
    best_epoch = -1

    for epoch in range(args.n_epochs):
        model.train()
        total_loss = 0.0
        total_steps = 0

        for input_nodes, pair_graph, neg_pair_graph, blocks in dataloader:
            x_batch = {
                m: blocks[0].srcdata[m].float()
                for m in modalities
            }

            pos_score, neg_score = model(pair_graph, neg_pair_graph, blocks, x_batch)

            score = torch.cat([pos_score, neg_score], dim=0)
            pos_label = torch.ones_like(pos_score)
            neg_label = torch.zeros_like(neg_score)
            labels = torch.cat([pos_label, neg_label], dim=0)

            loss = F.binary_cross_entropy_with_logits(score, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1

        avg_loss = total_loss / max(total_steps, 1)

        if (epoch + 1) % args.log_steps == 0:
            model.eval()
            with torch.no_grad():
                node_emb = model.inference(g, device, args.eval_batch_size)

                valid_src = edge_split["valid"]["source_node"]
                valid_dst = edge_split["valid"]["target_node"]
                valid_neg_dst = edge_split["valid"]["target_node_neg"]

                val_mrr, val_h10, val_h1 = compute_mrr(
                    model=model,
                    node_emb=node_emb,
                    src=valid_src,
                    dst=valid_dst,
                    neg_dst=valid_neg_dst,
                    device=device,
                    batch_size=max(256, args.eval_batch_size // 4),
                )

                test_src = edge_split["test"]["source_node"]
                test_dst = edge_split["test"]["target_node"]
                test_neg_dst = edge_split["test"]["target_node_neg"]

                test_mrr, test_h10, test_h1 = compute_mrr(
                    model=model,
                    node_emb=node_emb,
                    src=test_src,
                    dst=test_dst,
                    neg_dst=test_neg_dst,
                    device=device,
                    batch_size=max(256, args.eval_batch_size // 4),
                )

                if val_mrr > best_val_mrr:
                    best_val_mrr = val_mrr
                    best_epoch = epoch + 1
                    best_test_metrics = {
                        "mrr": test_mrr,
                        "hits@10": test_h10,
                        "hits@1": test_h1,
                    }
                    best_state = {
                        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "modalities": list(modalities),
                        "feat_name": args.feat_name,
                        "args": vars(args),
                        "best_epoch": best_epoch,
                        "val_mrr": val_mrr,
                        "val_hits@10": val_h10,
                        "val_hits@1": val_h1,
                        "test_mrr": test_mrr,
                        "test_hits@10": test_h10,
                        "test_hits@1": test_h1,
                    }
                    torch.save(best_state, args.save_path)

            print(
                f"Epoch {epoch + 1:03d} | "
                f"Loss {avg_loss:.4f} | "
                f"Val MRR {val_mrr:.4f} H@10 {val_h10:.4f} H@1 {val_h1:.4f} | "
                f"Test MRR {test_mrr:.4f} H@10 {test_h10:.4f} H@1 {test_h1:.4f}"
            )

    if best_state is not None:
        print(f"\nSaved best model to {args.save_path}")
        print(
            f"Best Epoch {best_epoch:03d} | "
            f"Best Val MRR: {best_val_mrr:.4f} | "
            f"Best Test MRR: {best_test_metrics['mrr']:.4f} | "
            f"Hits@10: {best_test_metrics['hits@10']:.4f} | "
            f"Hits@1: {best_test_metrics['hits@1']:.4f}"
        )

    return best_val_mrr, best_test_metrics


def main():
    args = get_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"Using dataset root: {args.data_root}")
    print(f"Feature: {args.feat_name}")
    print(f"Device: {device}")

    # ==========================
    # Load LP data
    # ==========================
    g, x_dict, edge_split = load_lp_dataset(args.data_root, args.feat_name)

    modalities = ["text", "visual"] if args.modality == "concat" else [args.modality]

    for m in modalities:
        g.ndata[m] = x_dict[m]

    g = dgl.remove_self_loop(g)
    g, reverse_eids = to_bidirected_with_reverse_mapping(g)

    g = g.to(device)
    reverse_eids = reverse_eids.to(device)
    seed_edges = torch.arange(g.num_edges()).to(device)

    in_dims = {
        m: x_dict[m].shape[1]
        for m in modalities
    }

    model = TeacherMMGNNMultiBranchLP(
        in_dims=in_dims,
        cfg=args,
        modalities=modalities,
    ).to(device)

    train_one_run(
        args=args,
        device=device,
        g=g,
        reverse_eids=reverse_eids,
        seed_edges=seed_edges,
        model=model,
        edge_split=edge_split,
        modalities=modalities,
    )


if __name__ == "__main__":
    main()
