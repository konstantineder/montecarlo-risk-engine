"""Record/replay independent CPU draws without changing the engine or autograd.

Replay asserts the operation, shape, dtype and call order. It retains the original
uncorrelated samples, so model-dependent correlation and state dynamics are still
evaluated (and differentiated) by the engine being tested.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
from unittest.mock import patch

import numpy as np
import torch


_DRAW_NAMES = ("randn", "rand", "randn_like", "rand_like")


def _describe(name, args, kwargs):
    if kwargs.get("out") is not None or kwargs.get("requires_grad", False):
        raise ValueError(f"Unsupported random operation in reference tape: {name}")
    if name.endswith("_like"):
        source = args[0]
        shape = tuple(source.shape)
        dtype = kwargs.get("dtype") or source.dtype
        device = kwargs.get("device") or source.device
    else:
        size = kwargs.get("size", args)
        if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
            size = size[0]
        shape = tuple(size)
        dtype = kwargs.get("dtype") or torch.get_default_dtype()
        device = kwargs.get("device") or "cpu"
    if torch.device(device).type != "cpu":
        raise ValueError("Reference random tapes require CPU tensors")
    return shape, str(dtype)


class RandomTape:
    def __init__(self, arrays=None, sequence=None):
        self.arrays = {} if arrays is None else arrays
        self.recording = sequence is None
        self.sequence = [] if sequence is None else sequence
        self.position = 0

    def _invoke(self, name, original, args, kwargs):
        shape, dtype = _describe(name, args, kwargs)
        if self.recording:
            draw = original(*args, **kwargs)
            sample = draw.detach().cpu().contiguous().numpy().copy()
            key = hashlib.sha256(
                str(sample.dtype).encode() + repr(sample.shape).encode() + sample.tobytes()
            ).hexdigest()
            self.arrays.setdefault(key, sample)
            self.sequence.append({"operation": name, "shape": list(shape), "dtype": dtype, "key": key})
            return draw
        if self.position >= len(self.sequence):
            raise AssertionError(f"Unexpected extra random draw #{self.position}: {name} {shape}")
        item = self.sequence[self.position]
        actual = (name, list(shape), dtype)
        expected = (item["operation"], item["shape"], item["dtype"])
        if actual != expected:
            raise AssertionError(f"Random draw #{self.position}: expected {expected}, got {actual}")
        self.position += 1
        sample = self.arrays[item["key"]]
        result = torch.from_numpy(sample.copy())
        if tuple(result.shape) != shape or str(result.dtype) != dtype:
            raise AssertionError("Invalid stored random draw shape or dtype")
        return result

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            for name in _DRAW_NAMES:
                original = getattr(torch, name)

                def wrapped(*args, _name=name, _original=original, **kwargs):
                    return self._invoke(_name, _original, args, kwargs)

                stack.enter_context(patch.object(torch, name, wrapped))
            yield
        if not self.recording and self.position != len(self.sequence):
            raise AssertionError(f"Consumed {self.position}/{len(self.sequence)} random draws")
