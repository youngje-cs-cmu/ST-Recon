"""
MERFISH Hypergraph Model with Geneformer embedding support.

Three gene embedding modes controlled by --gene_emb_mode:
  learned      : nn.Embedding trained from scratch (current baseline)
  geneformer   : frozen Geneformer embeddings + linear projection
  combined     : Geneformer (frozen) + learned, concatenated

Decoder updated to HybridDecoder: local kNN interpolation + global max pool
concatenated at each query point, giving the decoder both local spatial
context and a clean global cell-wide summary.
"""

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ── Dataset ───────────────────────────────────────────────────────────────────

class MERFISHDataset(Dataset):
    def __init__(self, h5_path, max_loci=1024, normalize_xyz=True):
        self.h5_path   = h5_path
        self.max_loci  = max_loci
        self.normalize = normalize_xyz

        with h5py.File(h5_path, "r") as f:
            self.indices   = f["indices"][:]
            self.n_cells   = self.indices.shape[0]
            self.has_voxel = "y_cell_map" in f

        print(f"Dataset: {self.n_cells} cells, voxel GT: {self.has_voxel}")

    def __len__(self):
        return self.n_cells

    def __getitem__(self, idx):
        with h5py.File(self.h5_path, "r") as f:
            start, end  = self.indices[idx]
            loci_xyz    = f["transcript_pos"][start:end].astype(np.float32)
            gene_onehot = f["transcript_vector"][start:end].astype(np.float32)
            voxel       = f["y_cell_map"][idx].astype(np.float32) \
                          if self.has_voxel else np.zeros((7,24,24), dtype=np.float32)

        gene_ids = gene_onehot.argmax(axis=1).astype(np.int64)
        N = len(gene_ids)

        if N > self.max_loci:
            idx_keep = np.random.choice(N, self.max_loci, replace=False)
            idx_keep = np.sort(idx_keep)
            loci_xyz = loci_xyz[idx_keep]
            gene_ids = gene_ids[idx_keep]
            N        = self.max_loci

        if self.normalize:
            loci_xyz = loci_xyz - loci_xyz.mean(axis=0)

        return {
            "loci_xyz":    torch.from_numpy(loci_xyz),
            "gene_ids":    torch.from_numpy(gene_ids),
            "he_index":    torch.zeros((2, 0), dtype=torch.long),
            "he_gene_ids": torch.zeros(0, dtype=torch.long),
            "n_nodes":     N,
            "n_he":        0,
            "voxel":       torch.from_numpy(voxel),
        }


def collate_fn(batch):
    keys = ["loci_xyz", "gene_ids", "he_gene_ids", "voxel"]
    out  = {k: [] for k in keys}
    he_index_list, batch_idx_list = [], []
    node_offset = he_offset = 0

    for b, item in enumerate(batch):
        for k in keys:
            out[k].append(item[k])
        hi = item["he_index"].clone()
        hi[0] += node_offset
        hi[1] += he_offset
        he_index_list.append(hi)
        batch_idx_list.append(
            torch.full((item["n_nodes"],), b, dtype=torch.long))
        node_offset += item["n_nodes"]
        he_offset   += item["n_he"]

    return {
        "loci_xyz":    torch.cat(out["loci_xyz"],    dim=0),
        "gene_ids":    torch.cat(out["gene_ids"],    dim=0),
        "he_gene_ids": torch.cat(out["he_gene_ids"], dim=0),
        "he_index":    torch.cat(he_index_list,      dim=1),
        "batch_idx":   torch.cat(batch_idx_list,     dim=0),
        "voxel":       torch.stack(out["voxel"],     dim=0),
        "n_nodes":     node_offset,
        "n_he":        he_offset,
    }


# ── Gene Embedding Module ─────────────────────────────────────────────────────

class GeneEmbedding(nn.Module):
    def __init__(self, n_genes=500, d_out=64, mode="learned",
                 geneformer_path=None):
        super().__init__()
        self.mode = mode

        if mode == "learned":
            self.emb    = nn.Embedding(n_genes, d_out)
            self._d_out = d_out

        elif mode == "geneformer":
            assert geneformer_path is not None
            gf           = self._load_gf(geneformer_path, n_genes)
            self.gf_emb  = nn.Embedding.from_pretrained(gf, freeze=True)
            self.gf_proj = nn.Linear(gf.shape[1], d_out)
            self._d_out  = d_out

        elif mode == "combined":
            assert geneformer_path is not None
            gf            = self._load_gf(geneformer_path, n_genes)
            d_gf          = d_out // 2
            d_learned     = d_out - d_gf
            self.gf_emb      = nn.Embedding.from_pretrained(gf, freeze=True)
            self.gf_proj     = nn.Linear(gf.shape[1], d_gf)
            self.learned_emb = nn.Embedding(n_genes, d_learned)
            self._d_out      = d_out

        else:
            raise ValueError(f"Unknown mode: {mode}")

        print(f"GeneEmbedding mode='{mode}', d_out={self._d_out}")

    def _load_gf(self, path, n_genes):
        gf = np.load(path).astype(np.float32)
        assert gf.shape[0] == n_genes
        print(f"Loaded Geneformer embeddings: {gf.shape} from {path}")
        return torch.FloatTensor(gf)

    @property
    def d_out(self):
        return self._d_out

    def forward(self, gene_ids):
        if self.mode == "learned":
            return self.emb(gene_ids)
        elif self.mode == "geneformer":
            return self.gf_proj(self.gf_emb(gene_ids))
        elif self.mode == "combined":
            return torch.cat([
                self.gf_proj(self.gf_emb(gene_ids)),
                self.learned_emb(gene_ids),
            ], dim=-1)


# ── Graph Layers ──────────────────────────────────────────────────────────────

class KNNGraphLayer(nn.Module):
    def __init__(self, d_in, d_out, k=16):
        super().__init__()
        self.k = k
        self.msg_mlp = nn.Sequential(
            nn.Linear(d_in * 2, d_out),
            nn.LayerNorm(d_out),
            nn.GELU(),
            nn.Linear(d_out, d_out),
        )
        self.res = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, node_feats, node_pos, batch_idx, n_nodes):
        out = torch.zeros(n_nodes, self.msg_mlp[-1].out_features,
                          device=node_feats.device)
        for b in torch.unique(batch_idx):
            mask   = batch_idx == b
            pos_b  = node_pos[mask]
            feat_b = node_feats[mask]
            idx_b  = mask.nonzero(as_tuple=True)[0]
            N_b    = pos_b.shape[0]
            k      = min(self.k, N_b - 1)

            dists  = torch.cdist(pos_b, pos_b)
            dists.fill_diagonal_(float("inf"))
            knn_i  = dists.topk(k, dim=1, largest=False).indices

            self_feat  = feat_b.unsqueeze(1).expand(-1, k, -1)
            neigh_feat = feat_b[knn_i]
            msg        = torch.cat([self_feat, neigh_feat], dim=-1)
            msg        = self.msg_mlp(msg).mean(dim=1)
            msg        = msg + self.res(feat_b)
            out[idx_b] = msg
        return out


class GlobalHELayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.node2he = nn.Sequential(
            nn.Linear(d_in, d_out), nn.LayerNorm(d_out),
            nn.GELU(), nn.Linear(d_out, d_out),
        )
        self.he2node = nn.Sequential(
            nn.Linear(d_out, d_out), nn.LayerNorm(d_out),
            nn.GELU(), nn.Linear(d_out, d_out),
        )
        self.res = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, node_feats, batch_idx, n_nodes):
        msg     = self.node2he(node_feats)
        n_cells = batch_idx.max().item() + 1
        he      = torch.zeros(n_cells, msg.shape[1], device=node_feats.device)
        cnt     = torch.zeros(n_cells, 1,            device=node_feats.device)
        he.scatter_add_(0, batch_idx.unsqueeze(1).expand_as(msg), msg)
        cnt.scatter_add_(0, batch_idx.unsqueeze(1),
                         torch.ones(n_nodes, 1, device=node_feats.device))
        he  = he / cnt.clamp(min=1)
        out = self.he2node(he)[batch_idx]
        return out + self.res(node_feats)


# ── Encoder ───────────────────────────────────────────────────────────────────

class KNNEncoder(nn.Module):
    def __init__(self, n_genes=500, d_gene=64, d_pos=32,
                 d_hidden=128, d_out=128, n_layers=3, k=16,
                 gene_emb_mode="learned", geneformer_path=None):
        super().__init__()
        self.gene_embedding = GeneEmbedding(
            n_genes=n_genes, d_out=d_gene,
            mode=gene_emb_mode, geneformer_path=geneformer_path,
        )
        self.pos_enc = nn.Sequential(
            nn.Linear(3, d_pos), nn.GELU(), nn.Linear(d_pos, d_pos),
        )
        d_node_init = self.gene_embedding.d_out + d_pos
        dims = [d_node_init] + [d_hidden] * (n_layers - 1) + [d_out]
        self.knn_layers = nn.ModuleList([
            KNNGraphLayer(dims[i], dims[i+1], k=k)
            for i in range(n_layers)
        ])
        self.global_he = GlobalHELayer(d_out, d_out)

    def forward(self, batch):
        loci_xyz  = batch["loci_xyz"]
        gene_ids  = batch["gene_ids"]
        batch_idx = batch["batch_idx"]
        n_nodes   = batch["n_nodes"]

        node_feats = torch.cat([
            self.gene_embedding(gene_ids),
            self.pos_enc(loci_xyz),
        ], dim=-1)

        for layer in self.knn_layers:
            node_feats = layer(node_feats, loci_xyz, batch_idx, n_nodes)

        node_feats = self.global_he(node_feats, batch_idx, n_nodes)
        return node_feats, loci_xyz


# ── Decoder (Hybrid: local kNN interp + global max pool) ─────────────────────
class IAEStyleDecoder(nn.Module):
    """
    IAE decoder with z skip-connected at every hidden layer.
    Stronger than OccNet's single-concat decoder.
    Used with our kNN+GlobalHE encoder → global max pool → z.
    """
    def __init__(self, d_z=128, d_hidden=256):
        super().__init__()
        self.fc0    = nn.Linear(d_z + 3,        d_hidden)
        self.fc1    = nn.Linear(d_z + d_hidden, d_hidden)
        self.fc2    = nn.Linear(d_z + d_hidden, d_hidden)
        self.fc3    = nn.Linear(d_z + d_hidden, d_hidden)
        self.fc_out = nn.Linear(d_hidden, 1)
        self.act    = nn.ReLU()

    def forward(self, query_pts, z):
        # query_pts: (B, M, 3)   z: (B, d_z)
        B, M, _ = query_pts.shape
        z_exp   = z.unsqueeze(1).expand(-1, M, -1)   # (B, M, d_z)

        h = self.act(self.fc0(torch.cat([z_exp, query_pts], dim=-1)))
        h = self.act(self.fc1(torch.cat([z_exp, h], dim=-1)))
        h = self.act(self.fc2(torch.cat([z_exp, h], dim=-1)))
        h = self.act(self.fc3(torch.cat([z_exp, h], dim=-1)))
        return self.fc_out(h).squeeze(-1)             # (B, M)


class CellShapeModel(nn.Module):
    def __init__(self, n_genes=500, d_gene=64, d_pos=32,
                 d_hidden=128, d_out=128, n_layers=3,
                 k_neighbors=8, k_graph=16,
                 gene_emb_mode="learned", geneformer_path=None):
        super().__init__()
        self.encoder = KNNEncoder(
            n_genes=n_genes, d_gene=d_gene, d_pos=d_pos,
            d_hidden=d_hidden, d_out=d_out, n_layers=n_layers, k=k_graph,
            gene_emb_mode=gene_emb_mode, geneformer_path=geneformer_path,
        )
        # IAE-style decoder takes global z (d_out dim)
        self.decoder = IAEStyleDecoder(d_z=d_out, d_hidden=d_hidden * 2)

    def get_voxel_query_pts(self, voxel_shape=(7, 24, 24), device="cpu"):
        D, H, W = voxel_shape
        zz = torch.linspace(-8, 8, D)
        yy = torch.linspace(-8, 8, H)
        xx = torch.linspace(-8, 8, W)
        gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
        return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).to(device)

    def forward(self, batch):
        device     = batch["loci_xyz"].device
        B          = batch["voxel"].shape[0]
        batch_idx  = batch["batch_idx"]

        node_feats, _ = self.encoder(batch)

        # Global max pool → z  (same as OccNet, but from our richer encoder)
        z = torch.full((B, node_feats.shape[1]), -1e9, device=device)
        z.scatter_reduce_(
            0,
            batch_idx.unsqueeze(1).expand_as(node_feats),
            node_feats, reduce="amax", include_self=True,
        )                                              # (B, d_out)

        query_pts = self.get_voxel_query_pts(device=device)
        query_pts = query_pts.unsqueeze(0).expand(B, -1, -1)  # (B, 4032, 3)

        logits = self.decoder(query_pts, z)            # (B, 4032)
        return logits.reshape(B, 7, 24, 24)

# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    h5_path         = sys.argv[1] if len(sys.argv) > 1 else "filtered_data.h5"
    geneformer_path = sys.argv[2] if len(sys.argv) > 2 else None
    gene_emb_mode   = sys.argv[3] if len(sys.argv) > 3 else "learned"

    dataset = MERFISHDataset(h5_path, max_loci=1024)
    loader  = DataLoader(dataset, batch_size=4, shuffle=True,
                         collate_fn=collate_fn, num_workers=0)

    model = CellShapeModel(
        n_genes=500, d_gene=64, d_pos=32,
        d_hidden=128, d_out=128, n_layers=3,
        k_graph=16, gene_emb_mode=gene_emb_mode,
        geneformer_path=geneformer_path,
    )
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    batch  = next(iter(loader))
    logits = model(batch)
    print(f"Output: {logits.shape}, Loss: "
          f"{F.binary_cross_entropy_with_logits(logits, batch['voxel']):.4f}")
    print("Smoke test passed.")