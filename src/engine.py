"""Train / evaluate loops shared by training, QAT and evaluation scripts."""
import torch
from .utils import AverageMeter


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, scheduler=None,
                    grad_clip=None):
    model.train()
    loss_m, acc_m = AverageMeter(), AverageMeter()
    use_amp = scaler is not None
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
            loss = criterion(out, y)
        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        if scheduler is not None:          # per-iteration schedule
            scheduler.step()
        n = y.size(0)
        loss_m.update(loss.item(), n)
        acc_m.update((out.argmax(1) == y).float().mean().item() * 100, n)
    return loss_m.avg, acc_m.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_m, acc_m = AverageMeter(), AverageMeter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss_m.update(criterion(out, y).item(), y.size(0))
        acc_m.update((out.argmax(1) == y).float().mean().item() * 100, y.size(0))
    return loss_m.avg, acc_m.avg
