"""
Compute IoU, Chamfer Distance, and F-Score for all models against GT.

Expects:
  - GT dir:   gt_pointclouds.npy  (n_cells, n_points, 3)
              gt_voxels.npy       (n_cells, 7, 24, 24)   [optional, computed from h5 if missing]
  - Pred dir: predicted_pointclouds.npy  (n_cells, n_points, 3)
              predicted_voxels.npy       (n_cells, 7, 24, 24)

Usage:
    python compute_metrics.py \
        --gt_dir ./eval/gt \
        --pred_dirs ./eval/cellcon ./eval/occnet ./eval/iae \
        --model_names Cellcon OccNet IAE \
        --output_dir ./eval/results
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ── Metrics ───────────────────────────────────────────────────────────────────

def iou_voxel(pred, gt):
    pred_bin = (pred > 0.5).astype(float)
    gt_bin   = (gt   > 0.5).astype(float)
    inter    = (pred_bin * gt_bin).sum()
    union    = ((pred_bin + gt_bin) > 0).sum()
    return float(inter / max(union, 1))


def chamfer_distance(pred_pts, gt_pts):
    """Symmetric L1 Chamfer Distance."""
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return float("inf")
    tree_pred = cKDTree(pred_pts)
    tree_gt   = cKDTree(gt_pts)
    d_p2g, _  = tree_gt.query(pred_pts)
    d_g2p, _  = tree_pred.query(gt_pts)
    return float((d_p2g.mean() + d_g2p.mean()) / 2)


def f_score(pred_pts, gt_pts, threshold=1.0):
    """F-Score at distance threshold (default 1 voxel unit)."""
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return 0.0
    tree_pred  = cKDTree(pred_pts)
    tree_gt    = cKDTree(gt_pts)
    d_p2g, _   = tree_gt.query(pred_pts)
    d_g2p, _   = tree_pred.query(gt_pts)
    precision  = float((d_p2g < threshold).mean())
    recall     = float((d_g2p < threshold).mean())
    if precision + recall < 1e-8:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def compute_all_metrics(pred_voxel, gt_voxel, pred_pts, gt_pts,
                        fscore_threshold=1.0):
    return {
        "iou":     iou_voxel(pred_voxel, gt_voxel),
        "chamfer": chamfer_distance(pred_pts, gt_pts),
        "fscore":  f_score(pred_pts, gt_pts, threshold=fscore_threshold),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir",          type=str, required=True,
                        help="Dir containing gt_pointclouds.npy "
                             "and gt_voxels.npy (or test.h5)")
    parser.add_argument("--pred_dirs",       type=str, nargs="+",
                        required=True,
                        help="Dirs containing predicted_pointclouds.npy "
                             "and predicted_voxels.npy")
    parser.add_argument("--model_names",     type=str, nargs="+",
                        required=True,
                        help="Names matching --pred_dirs order")
    parser.add_argument("--output_dir",      type=str, default="./eval/results")
    parser.add_argument("--fscore_threshold",type=float, default=1.0,
                        help="F-Score distance threshold in voxel units")
    parser.add_argument("--h5_path",         type=str, default=None,
                        help="test.h5 to load GT voxels if gt_voxels.npy "
                             "is missing from gt_dir")
    parser.add_argument("--max_cells", type=int, default=1000,
                    help="Only evaluate first N cells (for quick testing)")

    args = parser.parse_args()

    assert len(args.pred_dirs) == len(args.model_names), \
        "--pred_dirs and --model_names must have same length"

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load GT ───────────────────────────────────────────────────────────────
    gt_pc_path  = os.path.join(args.gt_dir, "gt_pointclouds.npy")
    gt_vox_path = os.path.join(args.gt_dir, "gt_voxels.npy")

    print("Loading GT point clouds ...")
    gt_pcs = np.load(gt_pc_path)    # (n_cells, n_points, 3)
    n_cells = gt_pcs.shape[0]
    print(f"GT point clouds: {gt_pcs.shape}")
    
    

    if os.path.exists(gt_vox_path):
        gt_voxels = np.load(gt_vox_path)
    elif args.h5_path:
        print("Loading GT voxels from h5 ...")
        import h5py
        with h5py.File(args.h5_path, "r") as f:
            gt_voxels = f["y_cell_map"][:].astype(np.float32)
        np.save(gt_vox_path, gt_voxels)
        print(f"Saved gt_voxels.npy → {gt_vox_path}")
    else:
        raise FileNotFoundError(
            f"gt_voxels.npy not found in {args.gt_dir} and "
            f"--h5_path not provided")

    print(f"GT voxels: {gt_voxels.shape}")
    assert gt_voxels.shape[0] == n_cells, \
        f"GT voxel count {gt_voxels.shape[0]} != PC count {n_cells}"
    
    if args.max_cells is not None:
        n_cells   = min(args.max_cells, n_cells)
        gt_pcs    = gt_pcs[:n_cells]
        gt_voxels = gt_voxels[:n_cells]
        print(f"Limiting to first {n_cells} cells")

   
    # ── Compute metrics per model ─────────────────────────────────────────────
    all_results = []

    for model_name, pred_dir in zip(args.model_names, args.pred_dirs):
        print(f"\n── {model_name} ({'─' * (40 - len(model_name))})")

        pred_vox_path = os.path.join(pred_dir, "predicted_voxels.npy")
        pred_pc_path  = os.path.join(pred_dir, "predicted_pointclouds.npy")

        assert os.path.exists(pred_vox_path), \
            f"Missing: {pred_vox_path}"
        assert os.path.exists(pred_pc_path), \
            f"Missing: {pred_pc_path}"

        pred_voxels = np.load(pred_vox_path)   # (n_cells, 7, 24, 24)
        pred_pcs    = np.load(pred_pc_path)    # (n_cells, n_points, 3)
        pred_voxels = pred_voxels[:n_cells]
        pred_pcs    = pred_pcs[:n_cells]

        assert pred_voxels.shape[0] == n_cells, \
            f"{model_name}: voxel count {pred_voxels.shape[0]} != {n_cells}"
        assert pred_pcs.shape[0] == n_cells, \
            f"{model_name}: pc count {pred_pcs.shape[0]} != {n_cells}"

        # Per-cell metrics
        rows = []
        for i in range(n_cells):
            m = compute_all_metrics(
                pred_voxels[i], gt_voxels[i],
                pred_pcs[i],    gt_pcs[i],
                fscore_threshold=args.fscore_threshold,
            )
            m["model"]     = model_name
            m["cell_index"] = i
            rows.append(m)

            if (i + 1) % 2000 == 0:
                print(f"  {i+1:,} / {n_cells:,}")

        df = pd.DataFrame(rows)

        # Summary
        iou_mean = df["iou"].mean()
        iou_std  = df["iou"].std()
        cd_mean  = df["chamfer"].mean()
        cd_std   = df["chamfer"].std()
        fs_mean  = df["fscore"].mean()
        fs_std   = df["fscore"].std()

        print(f"  IoU:     {iou_mean:.4f} ± {iou_std:.4f}")
        print(f"  Chamfer: {cd_mean:.4f} ± {cd_std:.4f}")
        print(f"  F-Score: {fs_mean:.4f} ± {fs_std:.4f}  "
              f"(threshold={args.fscore_threshold})")

        # Save per-cell CSV
        per_cell_path = os.path.join(args.output_dir,
                                     f"per_cell_{model_name}.csv")
        df.to_csv(per_cell_path, index=False)
        print(f"  Per-cell CSV → {per_cell_path}")

        all_results.append({
            "Model":          model_name,
            "IoU":            round(iou_mean,  4),
            "IoU_std":        round(iou_std,   4),
            "Chamfer":        round(cd_mean,   4),
            "Chamfer_std":    round(cd_std,    4),
            "FScore":         round(fs_mean,   4),
            "FScore_std":     round(fs_std,    4),
            "N":              n_cells,
        })

    # ── Summary table ─────────────────────────────────────────────────────────
    summary = pd.DataFrame(all_results)
    summary_path = os.path.join(args.output_dir, "summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"\n{'='*65}")
    print("SUMMARY")
    print(f"{'='*65}")
    print(summary.to_string(index=False))
    print(f"\nSaved → {summary_path}")

    # LaTeX table
    print(f"\n{'='*65}")
    print("LaTeX table (paste into paper):")
    print(f"{'='*65}")
    print("\\begin{tabular}{lcccccc}")
    print("\\toprule")
    print("& \\multicolumn{3}{c}{\\textbf{MERFISH}} \\\\")
    print("\\cmidrule(lr){2-4}")
    print("\\textbf{Method} & IoU $\\uparrow$ & "
          "CD $\\downarrow$ & F-Score $\\uparrow$ \\\\")
    print("\\midrule")
    for _, row in summary.iterrows():
        print(f"{row['Model']} & "
              f"{row['IoU']:.4f} & "
              f"{row['Chamfer']:.4f} & "
              f"{row['FScore']:.4f} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")


if __name__ == "__main__":
    main()