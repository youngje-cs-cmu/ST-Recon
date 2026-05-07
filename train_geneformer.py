"""
DDP Training — supports gene embedding mode switching.

Usage:

  # Baseline (learned indices):
  torchrun --nproc_per_node=4 train_geneformer.py \
      --h5_path ...filtered_data.h5 \
      --output_dir ./runs/learned \
      --gene_emb_mode learned

  # Geneformer only:
  torchrun --nproc_per_node=4 train_geneformer.py \
      --h5_path ...filtered_data.h5 \
      --output_dir ./runs/geneformer \
      --gene_emb_mode geneformer \
      --geneformer_path ./geneformer_embeddings.npy

  # Combined:
  torchrun --nproc_per_node=4 train_geneformer.py \
      --h5_path ...filtered_data.h5 \
      --output_dir ./runs/combined \
      --gene_emb_mode combined \
      --geneformer_path ./geneformer_embeddings.npy
"""

import os
import sys
import time
import argparse
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.append(os.path.dirname(__file__))
from merfish_hypergraph_geneformer import MERFISHDataset, collate_fn, CellShapeModel


def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size


def cleanup_ddp():
    dist.destroy_process_group()


def reduce_metrics(metrics, world_size):
    for k, v in metrics.items():
        t = torch.tensor(v, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        metrics[k] = (t / world_size).item()
    return metrics


def compute_metrics(logits, target):
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        pred  = (probs > 0.5).float()
        inter = (pred * target).sum(dim=(1,2,3))
        union = ((pred + target) > 0).float().sum(dim=(1,2,3))
        iou   = (inter / union.clamp(min=1)).mean().item()
        acc   = (pred == target).float().mean().item()
        bce   = F.binary_cross_entropy_with_logits(logits, target).item()
    return {"bce": bce, "iou": iou, "acc": acc}


class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("epoch,split,bce,iou,acc,lr,time_s\n")
        self.path = path

    def log(self, epoch, split, m, lr, t):
        with open(self.path, "a") as f:
            f.write(f"{epoch},{split},{m['bce']:.6f},{m['iou']:.6f},"
                    f"{m['acc']:.6f},{lr:.2e},{t:.1f}\n")
        print(f"  [{split}] bce={m['bce']:.4f}  iou={m['iou']:.4f}  "
              f"acc={m['acc']:.4f}")


def run_epoch(model, loader, optimizer, rank, world_size, train=True):
    model.train() if train else model.eval()
    total = {"bce": 0., "iou": 0., "acc": 0.}
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = {k: v.cuda(rank, non_blocking=True)
                     if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            logits = model(batch)
            target = batch["voxel"]
            loss   = F.binary_cross_entropy_with_logits(logits, target)
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            m = compute_metrics(logits.detach(), target.detach())
            for k in total:
                total[k] += m[k]
            n += 1
    avg = {k: v / max(n, 1) for k, v in total.items()}
    return reduce_metrics(avg, world_size)


def save_ckpt(state, path):
    torch.save(state, path)
    print(f"  Saved → {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5_path",         type=str, required=True)
    parser.add_argument("--output_dir",      type=str, default="./runs/exp")
    parser.add_argument("--batch_size",      type=int, default=16)
    parser.add_argument("--epochs",          type=int, default=100)
    parser.add_argument("--lr",              type=float, default=1e-4)
    parser.add_argument("--val_frac",        type=float, default=0.1)
    parser.add_argument("--max_loci",        type=int, default=1024)
    parser.add_argument("--num_workers",     type=int, default=4)
    parser.add_argument("--resume",          type=str, default=None)
    # Model
    parser.add_argument("--d_gene",          type=int, default=64)
    parser.add_argument("--d_hidden",        type=int, default=128)
    parser.add_argument("--d_out",           type=int, default=128)
    parser.add_argument("--n_layers",        type=int, default=3)
    parser.add_argument("--k_neighbors",     type=int, default=8)
    parser.add_argument("--k_graph",         type=int, default=16)
    # Gene embedding
    parser.add_argument("--gene_emb_mode",   type=str, default="learned",
                        choices=["learned", "geneformer", "combined"])
    parser.add_argument("--geneformer_path", type=str, default=None,
                        help="Path to geneformer_embeddings.npy")
    args = parser.parse_args()

    rank, world_size = setup_ddp()
    main_rank = rank == 0

    if main_rank:
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"Gene embedding mode: {args.gene_emb_mode}")
        print(f"World size: {world_size} | Effective batch: "
              f"{args.batch_size * world_size}")

    full_ds = MERFISHDataset(args.h5_path, max_loci=args.max_loci)
    n_val   = int(len(full_ds) * args.val_frac)
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    train_sampler = DistributedSampler(train_ds, world_size, rank,
                                       shuffle=True, seed=42)
    val_sampler   = DistributedSampler(val_ds,   world_size, rank,
                                       shuffle=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              sampler=train_sampler, collate_fn=collate_fn,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              sampler=val_sampler, collate_fn=collate_fn,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=True)

    model = CellShapeModel(
        n_genes=500, d_gene=args.d_gene, d_pos=32,
        d_hidden=args.d_hidden, d_out=args.d_out,
        n_layers=args.n_layers, k_neighbors=args.k_neighbors,
        k_graph=args.k_graph,
        gene_emb_mode=args.gene_emb_mode,
        geneformer_path=args.geneformer_path,
    ).cuda(rank)

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    if main_rank:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {n_params:,}")

    scaled_lr = args.lr * world_size
    optimizer = torch.optim.Adam(model.parameters(), lr=scaled_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10, verbose=main_rank)

    logger       = Logger(os.path.join(args.output_dir, "log.csv")) \
                   if main_rank else None
    start_epoch  = 0
    best_val_iou = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        state = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
        model.module.load_state_dict(state)
        start_epoch = ckpt["epoch"]
        if main_rank:
            print(f"Resumed from epoch {start_epoch}")

    t0 = torch.tensor(start_epoch, device="cuda")
    dist.broadcast(t0, src=0)
    start_epoch = t0.item()

    if main_rank:
        print(f"\nStarting training ({args.gene_emb_mode} embeddings) ...\n")

    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        if main_rank:
            print(f"Epoch {epoch+1}/{args.epochs}")

        t0 = time.time()
        train_m = run_epoch(model, train_loader, optimizer,
                            rank, world_size, train=True)
        t_train = time.time() - t0

        t1 = time.time()
        val_m = run_epoch(model, val_loader, optimizer,
                          rank, world_size, train=False)
        t_val = time.time() - t1

        if main_rank:
            lr = optimizer.param_groups[0]["lr"]
            logger.log(epoch+1, "train", train_m, lr, t_train)
            logger.log(epoch+1, "val",   val_m,   lr, t_val)
            scheduler.step(val_m["iou"])

            if val_m["iou"] > best_val_iou:
                best_val_iou = val_m["iou"]
                save_ckpt({
                    "epoch": epoch+1, "model": model.module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val_iou": best_val_iou, "args": vars(args),
                }, os.path.join(args.output_dir, "best.ckpt"))

            if (epoch+1) % 10 == 0:
                save_ckpt({
                    "epoch": epoch+1, "model": model.module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_val_iou": best_val_iou, "args": vars(args),
                }, os.path.join(args.output_dir, f"epoch_{epoch+1}.ckpt"))

            print(f"  Best val IoU: {best_val_iou:.4f}  "
                  f"[{t_train:.0f}s train / {t_val:.0f}s val]\n")

        dist.barrier()

    if main_rank:
        print(f"Done. Best val IoU: {best_val_iou:.4f}")
    cleanup_ddp()


if __name__ == "__main__":
    main()