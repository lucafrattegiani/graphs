"""Validation helpers for flow matching."""

import torch


def _validate_endpoints(source, target):
    if not isinstance(source, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("source and target must be tensors")
    if source.shape != target.shape:
        raise ValueError("Endpoint shapes must match")
    if source.device != target.device:
        raise ValueError("Endpoints must share a device")
    if not source.is_floating_point() or not target.is_floating_point():
        raise TypeError("Endpoints must be floating-point tensors")
