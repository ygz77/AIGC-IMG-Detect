import csv
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm

from dataset import CourseImages
from device import autocast, make_scaler, memory_backend

ROOT = Path(__file__).resolve().parent


def run_epoch(model, batches, device, optimizer=None, scaler=None, tb=None, offset=0, *,
              epoch_label="", label_smoothing=0.0, real_f1=False):
    training = optimizer is not None
    model.train(training)
    backend = memory_backend(device)
    totals = torch.zeros(2, device=device)
    if real_f1:
        real_counts = torch.zeros(2, dtype=torch.long, device=device)
    count = 0
    phase = "Train" if training else "Val"
    next_refresh = 0.0
    with torch.set_grad_enabled(training), tqdm(
        total=len(batches), desc=f"{epoch_label} {phase}".strip(), file=sys.stdout,
        dynamic_ncols=True, mininterval=0.25, miniters=1,
        bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]{postfix}",
    ) as progress:
        for i, batch in enumerate(batches, 1):
            x, y = batch[:2]
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with autocast(device, scaler is not None):
                logits = model(x)
                if logits.shape == (len(y), 1):
                    loss = F.binary_cross_entropy_with_logits(logits[:, 0], y.float())
                    pred = logits[:, 0] >= 0
                elif logits.shape == (len(y), 2):
                    if len(batch) == 3:
                        per_image = F.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)
                        loss = (per_image.float() * batch[2].to(device)).mean()
                    else:
                        loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
                    pred = logits.argmax(1)
                else:
                    raise ValueError(f"Unexpected logits shape {logits.shape}")
            if training:
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            totals[0] += loss.detach() * len(y)
            totals[1] += (pred == y).sum()
            if real_f1:
                # Real is label 0 here and label 1 in the reference ImageFolder.
                real_counts[0] += ((pred == 0) & (y == 0)).sum()
                real_counts[1] += (pred == 0).sum() + (y == 0).sum()
            count += len(y)
            log_step = tb is not None and (i == 1 or i % 50 == 0 or i == len(batches))
            # Limit GPU-to-CPU synchronization while keeping the display responsive.
            if log_step or time.monotonic() >= next_refresh or i == len(batches):
                avg_loss, avg_acc = (totals / count).tolist()
                name = "NPU" if device.type == "npu" else "GPU"
                mem = f"{name} {backend.memory_reserved(device) / 2**30:.2f}G " if backend else ""
                progress.set_postfix_str(f"{mem}loss {avg_loss:.4f} acc {avg_acc:.2%}", refresh=False)
                next_refresh = time.monotonic() + 0.25
                if log_step:
                    tb.add_scalar("Progress/running_loss", avg_loss, offset + i)
                    tb.add_scalar("Progress/running_accuracy", avg_acc, offset + i)
            progress.update(1)
    if not torch.isfinite(totals).all():
        raise RuntimeError("Non-finite loss")
    results = (totals / count).tolist()
    if real_f1:
        tp, denominator = real_counts.tolist()
        results.append(2 * tp / denominator if denominator else 0.0)
    return results


def loader_options(args, transform, device):
    workers = args.workers
    if workers and sys.platform.startswith("linux") and Path("/dev/shm").is_dir():
        # Float32 RGB images, two prefetched batches per worker plus the active batch.
        size = getattr(transform, "size", None) or getattr(transform, "data", {}).get("image_size", 32)
        batch_bytes = args.batch_size * (3 * size * size * 4 + 8)
        available = shutil.disk_usage("/dev/shm").free
        required = batch_bytes * (2 * workers + 1)
        if available < required:
            print(f"/dev/shm free {available / 2**20:.1f} MiB, estimated need "
                  f"{required / 2**20:.1f} MiB. Using num_workers=0.", flush=True)
            workers = 0
    opts = dict(batch_size=args.batch_size, num_workers=workers,
                pin_memory=args.pin_memory and device.type == "cuda")
    if workers and device.type == "npu":
        opts["multiprocessing_context"] = "spawn"
    return opts


def fit(args, setup, optimizer, device, tb):
    model = setup.model
    logs = Path(tb.log_dir)
    scheduler = None
    if args.warmup and args.epochs > args.warmup:
        warm = LinearLR(optimizer, start_factor=0.1, total_iters=args.warmup)
        cosine = CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup,
                                   eta_min=args.cosine_min_lr or 0.0)
        scheduler = SequentialLR(optimizer, [warm, cosine], milestones=[args.warmup])
    elif args.cosine_min_lr is not None:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.cosine_min_lr)
    loader_opts = loader_options(args, setup.train_transform, device)
    train_data = CourseImages("train", setup.train_transform)
    val_data = CourseImages("val", setup.eval_transform)
    train = DataLoader(train_data, shuffle=True, **loader_opts)
    val = DataLoader(val_data, **loader_opts)
    by_f1 = args.monitor == "real_f1"
    scaler = make_scaler(device, args.amp)
    backend = memory_backend(device)
    ckpt = ROOT / "checkpoints" / args.model / logs.name
    ckpt.mkdir(parents=True, exist_ok=True)
    best_path = ckpt / f"{args.model}_best.pt"
    print(f"Train {len(train.dataset)} | Validation {len(val.dataset)} | Batch size {args.batch_size}", flush=True)
    print(f"Checkpoint: {best_path}", flush=True)
    pending = best_path.with_suffix(".pt.tmp")
    best, best_acc, stale = -1, -1, 0
    with (logs / f"{args.model}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        header = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds", "peak_MiB"]
        writer.writerow(header + (["val_real_f1"] if by_f1 else []))
        for epoch in range(1, args.epochs + 1):
            label = f"{device} {args.model} Epoch {epoch}/{args.epochs}"
            start = time.perf_counter()
            if backend:
                backend.reset_peak_memory_stats(device)
            tr = run_epoch(model, train, device, optimizer, scaler, tb,
                           (epoch - 1) * len(train), epoch_label=label, label_smoothing=args.label_smoothing)
            va = run_epoch(model, val, device,
                           epoch_label=label, label_smoothing=args.label_smoothing, real_f1=by_f1)
            score = va[2] if by_f1 else va[1]
            best_acc = max(best_acc, va[1])
            peak = backend.max_memory_allocated(device) / 2**20 if backend else 0
            row = [epoch, *tr, *va[:2], time.perf_counter() - start, peak, *va[2:]]
            metrics = {
                "Loss/train": tr[0], "Loss/val": va[0],
                "Accuracy/train": tr[1], "Accuracy/val": va[1],
                "Accuracy/best_val": best_acc,
                "Optimizer/learning_rate": optimizer.param_groups[0]["lr"],
                "Resources/epoch_seconds": row[5], "Resources/peak_MiB": peak,
            }
            if by_f1:
                metrics["F1/val_real"] = score
                metrics["F1/best_val_real"] = max(best, score)
            for group in optimizer.param_groups:
                if group.get("name") in ("backbone", "head"):
                    metrics[f"Optimizer/{group['name']}_lr"] = group["lr"]
            for tag, value in metrics.items():
                tb.add_scalar(tag, value, epoch)
            tb.flush()
            print(f"Epoch {epoch} | train loss {tr[0]:.5f}, accuracy {tr[1]:.2%} | "
                  f"val loss {va[0]:.5f}, accuracy {va[1]:.2%} | {row[5]:.1f}s"
                  + (f" | Real F1 {score:.4%}" if by_f1 else ""), flush=True)
            writer.writerow(row)
            f.flush()
            if scheduler is not None:
                scheduler.step()
            if score > best:
                best, stale = score, 0
                # Replace the previous best only after the new file is fully written.
                try:
                    state = model.state_dict()
                    if device.type == "npu":
                        state = {key: tensor.cpu() for key, tensor in state.items()}
                    torch.save(dict(model=state, epoch=epoch, val_acc=va[1],
                                    monitor=args.monitor, best_score=best,
                                    args=vars(args), seed=args.seed, spec=setup.spec,
                                    config_yaml=(logs / "config.yaml").read_text(encoding="utf8")),
                               pending)
                    pending.replace(best_path)
                finally:
                    pending.unlink(missing_ok=True)
                print(f"Best validation {args.monitor} {best:.4%} (epoch {epoch}): {best_path}", flush=True)
            else:
                stale += 1
                if args.patience and stale >= args.patience:
                    break
    return best_path
