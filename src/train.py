"""Training entry point: python -m src.train --config configs/<name>.yaml [--resume]."""
import argparse
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config, load_config
from .data import build_plantvillage_datasets, make_loader
from .models import build_model
from .utils import (append_csv_row, count_parameters, describe_device, ensure_dir,
                    environment_info, get_device, write_json)

AUX_WEIGHT = 0.3  # weight of GoogLeNet auxiliary-classifier losses (only if aux heads are active)


def split_output(out) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Separate main logits from auxiliary logits.

    GoogLeNet with aux_logits=True returns a (main, aux2, aux1) tuple in training mode.
    """
    if isinstance(out, (tuple, list)):
        return out[0], [a for a in out[1:] if a is not None]
    return out, []


def compute_loss(out, target: torch.Tensor, criterion: nn.Module) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (loss, main_logits); adds weighted auxiliary losses when present."""
    main, aux = split_output(out)
    loss = criterion(main, target)
    for a in aux:
        loss = loss + AUX_WEIGHT * criterion(a, target)
    return loss, main


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                    device: torch.device, epoch: int) -> Tuple[float, float]:
    """Run one training epoch; return (mean loss, accuracy)."""
    model.train()
    use_amp = device.type == "cuda"
    loss_sum, correct, seen = 0.0, 0, 0
    for images, labels in tqdm(loader, desc=f"epoch {epoch} train", leave=False):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            loss, logits = compute_loss(model(images), labels, criterion)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        seen += labels.size(0)
    return loss_sum / seen, correct / seen


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Top-1 accuracy over a loader."""
    model.eval()
    correct, seen = 0, 0
    use_amp = device.type == "cuda"
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits, _ = split_output(model(images))
        correct += (logits.argmax(1) == labels).sum().item()
        seen += labels.size(0)
    return correct / seen


def save_checkpoint(path: Path, model, optimizer, scheduler, scaler, epoch: int,
                    best_acc: float, classes: List[str]) -> None:
    """Persist everything needed to resume or evaluate."""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "best_acc": best_acc, "classes": classes}, path)


def maybe_resume(path: Path, model, optimizer, scheduler, scaler, device) -> Tuple[int, float]:
    """Load last.pt if it exists; return (next_epoch, best_acc)."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    scaler.load_state_dict(ckpt["scaler"])
    print(f"Resumed from {path} (finished epoch {ckpt['epoch'] + 1})")
    return ckpt["epoch"] + 1, ckpt["best_acc"]


def write_run_info(cfg: Config, device: torch.device, num_params: int, out_dir: Path) -> None:
    """Store config + environment next to the results."""
    info = {"config": cfg.to_dict(), "environment": environment_info(device), "num_parameters": num_params}
    write_json(str(out_dir / "run_info.json"), info)


def fit(cfg: Config, resume: bool = False) -> None:
    """Full training procedure."""
    device = get_device()
    print(f"Device: {describe_device(device)}")
    out_dir = ensure_dir(cfg.output_dir)
    train_ds, test_ds, classes = build_plantvillage_datasets(cfg)
    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, cfg.batch_size, True, cfg.num_workers, cfg.seed, pin)
    test_loader = make_loader(test_ds, cfg.batch_size, False, cfg.num_workers, cfg.seed, pin)
    print(f"Train images: {len(train_ds)} | Test images: {len(test_ds)} | Classes: {len(classes)}")

    model = build_model(cfg.model_name, len(classes), cfg.pretrained, cfg.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=pin)
    write_run_info(cfg, device, count_parameters(model), out_dir)

    last_path, best_path, log_path = out_dir / "last.pt", out_dir / "best.pt", out_dir / "log.csv"
    start_epoch, best_acc = 0, 0.0
    if resume and last_path.exists():
        start_epoch, best_acc = maybe_resume(last_path, model, optimizer, scheduler, scaler, device)
    elif log_path.exists():
        log_path.unlink()  # fresh run: do not mix with an old log

    for epoch in range(start_epoch, cfg.epochs):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch + 1)
        test_acc = evaluate_accuracy(model, test_loader, device)
        scheduler.step()
        elapsed = time.perf_counter() - start
        append_csv_row(str(log_path), {"epoch": epoch + 1, "train_loss": round(train_loss, 5),
                                       "train_acc": round(train_acc, 5), "test_acc": round(test_acc, 5),
                                       "lr": lr, "epoch_time_s": round(elapsed, 2)})
        print(f"Epoch {epoch + 1}/{cfg.epochs} | loss {train_loss:.4f} | train acc {train_acc:.4f} | "
              f"test acc {test_acc:.4f} | lr {lr:.2e} | {elapsed:.1f}s")
        if test_acc > best_acc:
            best_acc = test_acc
            save_checkpoint(best_path, model, optimizer, scheduler, scaler, epoch, best_acc, classes)
        save_checkpoint(last_path, model, optimizer, scheduler, scaler, epoch, best_acc, classes)
    print(f"Done. Report the FINAL-epoch model: {last_path}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """CLI arguments."""
    parser = argparse.ArgumentParser(description="Train a plant disease classifier.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--resume", action="store_true", help="Continue from output_dir/last.pt.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Override config values, e.g. --set epochs=1 num_workers=0")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """Entry point."""
    args = parse_args(argv)
    fit(load_config(args.config, args.set), resume=args.resume)


if __name__ == "__main__":
    main()
