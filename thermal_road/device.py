"""Resolve the compute device for the experiment commands."""

import torch


def resolve_device(device: str) -> str:
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Compute device: {device}", flush=True)
    return device
