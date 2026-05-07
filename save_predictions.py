"""
Generate predicted point clouds from model checkpoints on the full test set.
Saves predicted voxels and point clouds for computing Chamfer Distance and
F-Score against the GT point clouds from generate_gt_pointclouds.py.

Workflow:
  1. Generate GT point clouds (run once):
       python generate_gt_pointclouds.py \
           --h5_path .../test.h5 \
           --output_dir ./eval/gt

  2. Run this script for each model:
       python save_predictions.py --model_type cellcon ...
       python save_predictions.py --model_type occnet ...
       python save_predictions.py --model_type iae ...

  3. Compute all metrics:
       python compute_metrics.py \
           --gt_dir ./eval/gt \
           --pred_dirs ./eval/cellcon ./eval/occnet ./eval/iae \
           --model_names Cellcon OccNet IAE

Usage:
    # Cellcon
    python save_predictions.py \
        --h5_path /grogu/datasets/vlm_dp/ka/split_data/test.h5 \
        --ckpt_path ./runs/cellcon_iae_decoder/best.ckpt \
        --output_dir ./eval/cellcon \
        --model_type cellcon

    # OccNet
    python save_predictions.py \
        --h5_path /grogu/datasets/vlm_dp/ka/split_data/test.h5 \
        --ckpt_path ./runs/occnet_merfish/best.ckpt \
        --output_dir ./eval/occnet \
        --model_type occnet

    # IAE
    python save_predictions.py \
        --h5_path /grogu/datasets/vlm_dp/ka/split_data/test.h5 \
        --ckpt_path ./runs/iae_merfish/best.ckpt \
        --output_dir ./eval/iae \
        --model_type iae
"""

import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(__file__))
from merfish_hypergraph_geneformer import (
    MERFISHDataset, collate_fn, CellShapeModel)


# ── Voxel coordinate grid ─────────────────────────────────────────────────────

def get_voxel_coords(voxel_shape=(7, 24, 24)):
    D, H, W = voxel_shape
    z = np.linspace(-8, 8, D)
    y = np.linspace(-8, 8, H)
    x = np.linspace(-8, 8, W)
    gz, gy, gx = np.meshgrid(z, y, x, indexing="ij")
    return np.stack([gx, gy, gz], axis=-1).astype(np.float32)

VOXEL_COORDS = get_voxel_coords()


# ── Surface point cloud sampling ──────────────────────────────────────────────

def sample_surface(voxel, n_points, rng):
    """Sample n_points from the surface of a binary voxel grid."""
    D, H, W = voxel.shape
    occ     = (voxel > 0.5)

    # Find surface voxels: occupied with at least one empty face neighbour
    surface = np.zeros_like(occ)
    surface[1:,  :,  :] |= occ[1:,  :,  :] & ~occ[:-1,  :,  :]
    surface[:-1, :,  :] |= occ[:-1, :,  :] & ~occ[1:,   :,  :]
    surface[:,  1:,  :] |= occ[:,  1:,  :] & ~occ[:,  :-1,  :]
    surface[:, :-1,  :] |= occ[:, :-1,  :] & ~occ[:,   1:,  :]
    surface[:,  :,  1:] |= occ[:,  :,  1:] & ~occ[:,   :, :-1]
    surface[:,  :, :-1] |= occ[:,  :, :-1] & ~occ[:,   :,  1:]

    z_idx, y_idx, x_idx = np.where(surface)

    # Fallback to volume if empty surface (e.g. single voxel)
    if len(z_idx) == 0:
        z_idx, y_idx, x_idx = np.where(occ)
        if len(z_idx) == 0:
            return np.zeros((n_points, 3), dtype=np.float32)

    voxel_size_z = 16.0 / (D - 1)
    voxel_size_y = 16.0 / (H - 1)
    voxel_size_x = 16.0 / (W - 1)

    chosen = rng.integers(0, len(z_idx), size=n_points)
    pts    = VOXEL_COORDS[z_idx[chosen], y_idx[chosen], x_idx[chosen]].copy()
    pts[:, 0] += rng.uniform(-voxel_size_x / 2, voxel_size_x / 2, n_points)
    pts[:, 1] += rng.uniform(-voxel_size_y / 2, voxel_size_y / 2, n_points)
    pts[:, 2] += rng.uniform(-voxel_size_z / 2, voxel_size_z / 2, n_points)

    return pts.astype(np.float32)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(ckpt_path, model_type, geneformer_path, device):
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved = ckpt.get("args", {})
    print(f"Checkpoint epoch={ckpt.get('epoch','?')}  "
          f"best_val_iou={ckpt.get('best_val_iou','?')}")

    if model_type == "occnet":
        from train_occnet import OccNet
        model = OccNet(
            n_genes  = saved.get("n_genes",  500),
            d_gene   = saved.get("d_gene",    64),
            d_pos    = 32,
            d_hidden = saved.get("d_hidden", 256),
            d_z      = saved.get("d_z",      256),
        )

    elif model_type == "iae":
        from train_iae import IAE
        model = IAE(
            n_genes    = saved.get("n_genes",    500),
            d_gene     = saved.get("d_gene",      64),
            d_pos      = 32,
            d_z        = saved.get("d_z",        256),
            d_hidden   = saved.get("d_hidden",   256),
            lambda_reg = saved.get("lambda_reg", 1e-4),
        )

    else:  # cellcon
        gene_emb_mode = saved.get("gene_emb_mode", "learned")
        gf_path       = geneformer_path or saved.get("geneformer_path", None)
        print(f"gene_emb_mode={gene_emb_mode}  geneformer_path={gf_path}")
        model = CellShapeModel(
            n_genes         = saved.get("n_genes",    500),
            d_gene          = saved.get("d_gene",      64),
            d_pos           = 32,
            d_hidden        = saved.get("d_hidden",   128),
            d_out           = saved.get("d_out",       128),
            n_layers        = saved.get("n_layers",      3),
            k_neighbors     = saved.get("k_neighbors",   8),
            k_graph         = saved.get("k_graph",       16),
            gene_emb_mode   = gene_emb_mode,
            geneformer_path = gf_path,
        )

    state = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval()
    return model.to(device)


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, device):
    all_preds = []
    for i, batch in enumerate(loader):
        batch  = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                  for k, v in batch.items()}
        logits = model(batch)
        pred   = (torch.sigmoid(logits) > 0.5).float()
        all_preds.append(pred.cpu().numpy())
        if (i + 1) % 50 == 0:
            n_done = min((i + 1) * loader.batch_size, len(loader.dataset))
            print(f"  Inference: {n_done:,} / {len(loader.dataset):,}")
    return np.concatenate(all_preds, axis=0)   # (n_cells, 7, 24, 24)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5_path",         type=str, required=True,
                        help="Path to test.h5")
    parser.add_argument("--ckpt_path",       type=str, required=True)
    parser.add_argument("--output_dir",      type=str, required=True)
    parser.add_argument("--model_type",      type=str, default="cellcon",
                        choices=["cellcon", "occnet", "iae"])
    parser.add_argument("--geneformer_path", type=str, default=None)
    parser.add_argument("--max_loci",        type=int, default=1024)
    parser.add_argument("--batch_size",      type=int, default=64)
    parser.add_argument("--num_workers",     type=int, default=4)
    parser.add_argument("--n_points",        type=int, default=100000,
                        help="Surface points to sample per cell")
    parser.add_argument("--seed",            type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  model: {args.model_type}")
    print(f"Test h5: {args.h5_path}")

    # Load model
    model = load_model(args.ckpt_path, args.model_type,
                       args.geneformer_path, device)

    # Dataset — full test set, no splitting
    ds     = MERFISHDataset(args.h5_path, max_loci=args.max_loci)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=(args.num_workers > 0))
    n_cells = len(ds)
    print(f"Test cells: {n_cells:,}")

    # ── Inference ─────────────────────────────────────────────────────────────
    print("\nRunning inference ...")
    pred_voxels = run_inference(model, loader, device)  # (n, 7, 24, 24)
    print(f"Predicted voxels: {pred_voxels.shape}")

    voxel_path = os.path.join(args.output_dir, "predicted_voxels.npy")
    np.save(voxel_path, pred_voxels)
    print(f"Saved → {voxel_path}")

    # ── Sample predicted point clouds ─────────────────────────────────────────
    print(f"\nSampling {args.n_points:,} surface points per cell ...")
    rng      = np.random.default_rng(args.seed)
    pred_pcs = np.zeros((n_cells, args.n_points, 3), dtype=np.float32)

    for i, voxel in enumerate(pred_voxels):
        pred_pcs[i] = sample_surface(voxel, args.n_points, rng)
        if (i + 1) % 2000 == 0:
            print(f"  {i+1:,} / {n_cells:,}")

    pc_path = os.path.join(args.output_dir, "predicted_pointclouds.npy")
    np.save(pc_path, pred_pcs)
    print(f"Saved → {pc_path}")
    print(f"Shape: {pred_pcs.shape}  ({pred_pcs.nbytes / 1e9:.2f} GB)")

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\nSanity check (first 3 cells):")
    for i in range(min(3, n_cells)):
        occ = int((pred_voxels[i] > 0.5).sum())
        pc  = pred_pcs[i]
        nonzero = (pc.sum(axis=1) != 0).sum()
        print(f"  Cell {i}: occ_voxels={occ}  nonzero_pts={nonzero}  "
              f"range x=[{pc[:,0].min():.2f}, {pc[:,0].max():.2f}]")

    print(f"\nDone. Outputs in {args.output_dir}/")
    print(f"  predicted_voxels.npy       ← for IoU")
    print(f"  predicted_pointclouds.npy  ← for Chamfer + F-Score")


if __name__ == "__main__":
    main()