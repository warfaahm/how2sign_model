import torch


def save_checkpoint(model, optimizer, scheduler, epoch, filepath="checkpoint.pt"):
    """
    Save training checkpoint including model, optimizer, scheduler, and epoch.
    """
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    torch.save(ckpt, filepath)
    print(f"Saved checkpoint to {filepath}")


def load_checkpoint(model, optimizer=None, scheduler=None, filepath="checkpoint.pt", device=None):
    """
    Load checkpoint. Returns the epoch it was saved at.
    If optimizer or scheduler is provided, their states will be restored too.
    """
    map_location = device if device is not None else "cpu"
    ckpt = torch.load(filepath, map_location=map_location)

    model.load_state_dict(ckpt["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    epoch = ckpt["epoch"]
    print(f"Loaded checkpoint from {filepath}, epoch {epoch}")
    return epoch