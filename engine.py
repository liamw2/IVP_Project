import json
import time
from pathlib import Path

import torch

from metrics import psnr
from model import sobel_edge


def charbonnier_loss(pred, target, eps=1e-6):
    return torch.sqrt((pred - target) ** 2 + eps).mean()


def edge_loss(pred, target):
    """Charbonnier loss on Sobel edge maps."""
    return charbonnier_loss(sobel_edge(pred), sobel_edge(target))


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns (mean Charbonnier loss, mean per-image PSNR)."""
    model.eval()
    total, n, psnrs = 0.0, 0, []
    for f0, ft, f1 in loader:
        f0, ft, f1 = f0.to(device), ft.to(device), f1.to(device)
        pred = model(f0, f1)
        total += charbonnier_loss(pred, ft).item() * f0.size(0)
        n += f0.size(0)
        for p, g in zip(pred.cpu(), ft.cpu()):
            psnrs.append(psnr(p, g))
    return total / n, sum(psnrs) / len(psnrs)


def train_model(model, train_loader, val_loader, device, num_epochs, lr, name, min_lr=1e-6,
                edge_weight=0.0):
    Path("checkpoints").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    best_path = Path("checkpoints") / f"{name}.pt"
    last_path = Path("checkpoints") / f"{name}_last.pt"
    log_path = Path("logs") / f"{name}.txt"
    hist_path = Path("logs") / f"{name}.json"

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=min_lr)
    history = {"train_loss": [], "val_loss": [], "val_psnr": [], "lr": []}
    best_val_psnr = 0.0

    for epoch in range(num_epochs):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for f0, ft, f1 in train_loader:
            f0, ft, f1 = f0.to(device), ft.to(device), f1.to(device)
            pred = model(f0, f1)
            loss = charbonnier_loss(pred, ft)
            if edge_weight > 0:
                loss = loss + edge_weight * edge_loss(pred, ft)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * f0.size(0)
            n += f0.size(0)
        train_loss = total / n
        val_loss, val_psnr = evaluate(model, val_loader, device)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["lr"].append(lr_now)

        flag = ""
        if val_psnr > best_val_psnr:
            best_val_psnr = val_psnr
            torch.save(model.state_dict(), best_path)
            flag = "  (best)"
        torch.save(model.state_dict(), last_path)

        msg = (f"epoch {epoch + 1:3d}/{num_epochs} | lr {lr_now:.2e} | train loss {train_loss:.4f} | "
               f"val loss {val_loss:.4f} | val PSNR {val_psnr:.2f} | {time.time() - t0:.0f}s{flag}")
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        hist_path.write_text(json.dumps(history))

    print(f"best val PSNR {best_val_psnr:.2f}", flush=True)
    return history