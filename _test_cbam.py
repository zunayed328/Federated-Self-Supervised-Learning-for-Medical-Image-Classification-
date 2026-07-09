"""Quick smoke test for CBAM module — runs from project root."""
import sys
import os
# Ensure project root is on path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.cbam import CBAM, ChannelAttention, SpatialAttention, count_cbam_parameters, create_cbam_block
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")

# Smoke test: create CBAM and run a forward pass
cbam = CBAM(in_channels=64, reduction_ratio=16, spatial_kernel_size=7)
x = torch.randn(2, 64, 28, 28)
out = cbam(x)

assert out.shape == x.shape, f"FAIL: expected {x.shape}, got {out.shape}"
assert not torch.allclose(out, x), "FAIL: attention not applied"

# Parameter count
total, trainable = count_cbam_parameters(64)
print(f"CBAM(64 channels) — total params: {total:,}, trainable: {trainable:,}")

# Factory function
block = create_cbam_block(128)
assert isinstance(block, CBAM)
assert block.in_channels == 128

print("\nALL SMOKE TESTS PASSED")
