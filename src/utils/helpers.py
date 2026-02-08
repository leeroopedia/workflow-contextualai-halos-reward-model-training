"""
Utility functions for distributed training, tensor operations, and logging.
"""

from typing import Dict, Union

import torch
import torch.distributed as dist
import torch.nn as nn


def rank0_print(*args, **kwargs) -> None:
    """Print only on rank 0 in distributed settings."""
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kwargs)


def on_rank0() -> bool:
    """Check if the current process is rank 0."""
    return (not dist.is_initialized()) or (dist.get_rank() == 0)


def pad_to_length(
    tensor: torch.Tensor,
    length: int,
    pad_value: Union[int, float],
    dim: int = -1,
) -> torch.Tensor:
    """Pad a tensor to a target length along a given dimension."""
    if tensor.size(dim) >= length:
        return tensor
    pad_size = list(tensor.shape)
    pad_size[dim] = length - tensor.size(dim)
    return torch.cat(
        [tensor, pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device)],
        dim=dim,
    )


def masked_mean(values: torch.Tensor, mask: torch.Tensor, axis=None) -> torch.Tensor:
    """Compute mean of tensor over non-masked values."""
    if axis is not None:
        return (values * mask).sum(axis=axis) / mask.sum(axis=axis)
    return (values * mask).sum() / mask.sum()


def formatted_dict(d: Dict) -> Dict:
    """Format float values in a dictionary for readable logging."""
    return {k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in d.items()}


def disable_dropout(model: nn.Module) -> None:
    """Disable all dropout layers in a model."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0


def delete_dicts(*dicts: Dict) -> None:
    """Delete all items inside the given dictionaries to free memory."""
    for d in dicts:
        for k in list(d.keys()):
            del d[k]
