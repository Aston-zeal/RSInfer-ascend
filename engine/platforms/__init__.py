"""Platforms (doc/specs/platform.md). A topology role names the one its processes run on."""

PLATFORMS = ("fake", "torch_eager", "ascend_eager", "cuda_graph")
"""``fake``: CI's platform for the engine's mechanisms, no tensors. ``torch_eager``: real tensors
on the CPU or the process's CUDA devices, no graphs. ``cuda_graph``: CUDA tensors and graphs.
``ascend_eager``: torch_npu tensors and streams on visible NPUs."""
