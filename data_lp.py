import os
import torch
import dgl


def _must_exist(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")


def load_feat(root, feat_name):
    path = os.path.join(root, f"{feat_name}_feat.pt")
    _must_exist(path)
    feat = torch.load(path, map_location="cpu")
    if not isinstance(feat, torch.Tensor):
        raise TypeError(f"{path} must be a torch.Tensor, got {type(feat)}")
    return feat.float()


def split_modal_feat(feat):
    """
    feat = [text_feat | visual_feat]
    """
    feat_dim = feat.shape[1]
    half_dim = feat_dim // 2

    text_feat = feat[:, :half_dim].contiguous()
    visual_feat = feat[:, half_dim:].contiguous()

    return {
        "text": text_feat,
        "visual": visual_feat,
    }


def load_edge_split(root):
    split_path = os.path.join(root, "lp-edge-split.pt")
    _must_exist(split_path)
    edge_split = torch.load(split_path, map_location="cpu")
    if not isinstance(edge_split, dict):
        raise TypeError(f"{split_path} must be dict, got {type(edge_split)}")
    return edge_split


def build_train_graph(edge_split, num_nodes):
    """
    Build the training graph from train source_node and target_node only.
    """
    src = edge_split["train"]["source_node"]
    dst = edge_split["train"]["target_node"]

    if not torch.is_tensor(src):
        src = torch.tensor(src)
    if not torch.is_tensor(dst):
        dst = torch.tensor(dst)

    g = dgl.graph((src.long(), dst.long()), num_nodes=num_nodes)
    return g


def load_lp_dataset(root, feat_name):
    """
    Returns:
        g: dgl graph built from train edges only
        x_dict: {"text":..., "visual":...}
        edge_split: official split dict
    """
    mapping_path = os.path.join(root, "node_mapping.pt")
    _must_exist(mapping_path)

    feat = load_feat(root, feat_name)
    x_dict = split_modal_feat(feat)
    edge_split = load_edge_split(root)

    num_nodes = feat.shape[0]
    g = build_train_graph(edge_split, num_nodes)

    return g, x_dict, edge_split
