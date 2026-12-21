"""ringlink: importing this registers the "ringlink" torch.distributed backend.

    import ringlink, torch.distributed as dist
    dist.init_process_group("ringlink")   # CPU tensors; DDP works unchanged
"""
import torch
import torch.distributed as dist

from . import _C


def _create(store, rank, size, timeout):
    return _C.create_backend(store, rank, size, timeout.total_seconds())


dist.Backend.register_backend("ringlink", _create, devices=["cpu"])
