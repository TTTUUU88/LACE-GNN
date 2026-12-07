import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
import dgl
import dgl.nn as dglnn
from dgl.dataloading import DataLoader, MultiLayerFullNeighborSampler


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=None, dropout=0.0):
        super().__init__()
        hidden_dim = hidden_dim or out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class TeacherLayerMultiBranchLP(nn.Module):
    def __init__(
        self,
        modalities,
        in_dims,
        d_model,
        gate_hidden=128,
        ft_hidden=256,
        dropout=0.2,
    ):
        super().__init__()
        self.modalities = modalities
        self.d_model = d_model
        self.dropout = dropout

        # MP: modality projection
        self.mp = nn.ModuleDict({
            m: nn.Linear(in_dims[m], d_model)
            for m in modalities
        })

        # MF: gated fusion
        self.gate = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(d_model, gate_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden, 1),
            )
            for m in modalities
        })

        # GP: graph propagation
        self.sage_modal = nn.ModuleDict({
            m: dglnn.SAGEConv(d_model, d_model, "mean")
            for m in modalities
        })
        self.sage_fused = dglnn.SAGEConv(d_model, d_model, "mean")

        # FT: feature transform
        self.ft_modal = nn.ModuleDict({
            m: MLP(d_model, d_model, hidden_dim=ft_hidden, dropout=dropout)
            for m in modalities
        })
        self.ft_fused = MLP(d_model, d_model, hidden_dim=ft_hidden, dropout=dropout)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, block, x_dict):
        """
        x_dict[m]: [num_src_nodes, dim]
        output: dict of [num_dst_nodes, d_model]
        """
        # MP
        s_dict = {m: self.mp[m](x_dict[m]) for m in self.modalities}  # [Ns, d]

        # MF
        gated_sum = 0.0
        for m in self.modalities:
            g = torch.sigmoid(self.gate[m](s_dict[m]))  # [Ns, 1]
            gated_sum = gated_sum + g * s_dict[m]
        z_fused = gated_sum  # [Ns, d]

        # GP
        h_modal = {}
        for m in self.modalities:
            h = self.sage_modal[m](block, s_dict[m])   # [Nd, d]
            h_modal[m] = F.relu(h, inplace=True)

        h_fused = self.sage_fused(block, z_fused)      # [Nd, d]
        h_fused = F.relu(h_fused, inplace=True)

        # FT
        ft_fused = self.ft_fused(h_fused)

        out_dict = {}
        num_dst = block.num_dst_nodes()

        for m in self.modalities:
            ft_m = self.ft_modal[m](h_modal[m])
            skip = s_dict[m][:num_dst]

            out = skip + ft_m + ft_fused
            out = self.norm(out)
            out = F.dropout(out, p=self.dropout, training=self.training)
            out_dict[m] = out

        return out_dict


class TeacherMMGNNMultiBranchLP(nn.Module):
    def __init__(self, in_dims, cfg, modalities=("text", "visual")):
        super().__init__()

        self.modalities = list(modalities)
        self.num_layers = cfg.num_layers
        self.d_model = cfg.hidden_dim
        self.dropout = cfg.dropout
        self.decoder_type = cfg.decoder

        gate_hidden = getattr(cfg, "gate_hidden", max(64, cfg.hidden_dim // 2))
        ft_hidden = getattr(cfg, "fs_hidden", cfg.hidden_dim)

        layers = []
        cur_in_dims = in_dims

        for _ in range(cfg.num_layers):
            layers.append(
                TeacherLayerMultiBranchLP(
                    modalities=self.modalities,
                    in_dims=cur_in_dims,
                    d_model=cfg.hidden_dim,
                    gate_hidden=gate_hidden,
                    ft_hidden=ft_hidden,
                    dropout=cfg.dropout,
                )
            )
            cur_in_dims = {m: cfg.hidden_dim for m in self.modalities}

        self.layers = nn.ModuleList(layers)

        if self.decoder_type == "mlp":
            self.predictor = nn.Sequential(
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(cfg.hidden_dim, 1),
            )
        elif self.decoder_type == "dot":
            self.predictor = None
        else:
            raise ValueError(f"Unknown decoder: {self.decoder_type}")

    def _fuse_modalities(self, x_dict):
        return torch.stack([x_dict[m] for m in self.modalities], dim=0).mean(dim=0)

    def _decode_pair(self, h_src, h_dst):
        if self.decoder_type == "mlp":
            return self.predictor(h_src * h_dst).squeeze(-1)
        elif self.decoder_type == "dot":
            return (h_src * h_dst).sum(dim=-1)
        else:
            raise ValueError(f"Unknown decoder type: {self.decoder_type}")

    def encode_blocks(self, blocks, x_dict, return_modal_dict=False):
        for layer, block in zip(self.layers, blocks):
            x_dict = layer(block, x_dict)

        fused = self._fuse_modalities(x_dict)

        if return_modal_dict:
            return fused, x_dict
        return fused

    def forward(self, pair_graph, neg_pair_graph, blocks, x_dict):
        node_emb = self.encode_blocks(blocks, x_dict)

        pos_src, pos_dst = pair_graph.edges()
        neg_src, neg_dst = neg_pair_graph.edges()

        pos_score = self._decode_pair(node_emb[pos_src], node_emb[pos_dst])
        neg_score = self._decode_pair(node_emb[neg_src], node_emb[neg_dst])

        return pos_score, neg_score

    @torch.no_grad()
    def inference(self, g, device, batch_size, return_modal_dict=False):
        self.eval()

        cur_feats = {
            m: g.ndata[m].float().cpu()
            for m in self.modalities
        }

        sampler = MultiLayerFullNeighborSampler(1, prefetch_node_feats=self.modalities)

        dataloader = DataLoader(
            g,
            torch.arange(g.num_nodes()).to(g.device),
            sampler,
            device=device,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
        )

        buffer_device = torch.device("cpu")
        pin_memory = (buffer_device != device)

        for layer in self.layers:
            next_feats = {
                m: torch.empty(
                    g.num_nodes(),
                    self.d_model,
                    device=buffer_device,
                    pin_memory=pin_memory,
                )
                for m in self.modalities
            }

            for input_nodes, output_nodes, blocks in tqdm.tqdm(dataloader, desc="Inference"):
                block = blocks[0]
                input_nodes_cpu = input_nodes.to("cpu")
                output_nodes_cpu = output_nodes.to("cpu")
                x_batch = {
                    m: cur_feats[m][input_nodes_cpu].to(device)
                    for m in self.modalities
                }

                out_dict = layer(block, x_batch)

                for m in self.modalities:
                    next_feats[m][output_nodes_cpu] = out_dict[m].to(buffer_device)

            cur_feats = next_feats

        fused = self._fuse_modalities(cur_feats)

        if return_modal_dict:
            return fused, cur_feats
        return fused
