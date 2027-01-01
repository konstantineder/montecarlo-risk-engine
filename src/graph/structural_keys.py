"""Value identity for immutable non-differentiable graph inputs.

Do not use Tensor.__eq__ for a constant leaf. A tensor's value alone
does not identify an independent differentiable input.
"""
import torch


def constant_key(value):
    """Exact tensor literal identity, or None for a separately bound input."""
    if (type(value) is not torch.Tensor or value.requires_grad or value.grad_fn is not None
            or value.layout != torch.strided or value.is_quantized or value.is_complex()):
        return None
    tensor = value.detach().cpu().contiguous()
    if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
        return None
    return (
        torch.Tensor, str(value.dtype), str(value.device), tuple(value.shape),
        tuple(value.stride()), tensor.reshape(-1).view(torch.uint8).numpy().tobytes(),
    )
