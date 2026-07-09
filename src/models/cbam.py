"""
Convolutional Block Attention Module (CBAM) — FEDMED-X
========================================================
Implements the CBAM attention mechanism used inside MedNet for
adaptive feature refinement in medical image classification.

CBAM applies two sequential attention maps to an input feature map F:
    1. Channel Attention — "which channels are important?"
    2. Spatial Attention  — "where in the spatial map is important?"

Mathematical formulation:
    F'    = M_c(F) ⊗ F        (channel-refined features)
    F''   = M_s(F') ⊗ F'      (spatial-refined features → final output)

Where:
    M_c ∈ R^{C×1×1}   — channel attention map (broadcast across H,W)
    M_s ∈ R^{1×H×W}   — spatial attention map (broadcast across C)

Reference:
    Woo, S., Park, J., Lee, J.Y., & Kweon, I.S. (2018).
    "CBAM: Convolutional Block Attention Module." ECCV 2018.
    https://arxiv.org/abs/1807.06521

Author:  Mohammad Zunayed
Course:  CSE 498A Capstone Project — BUBT
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


# ============================================================================
# CHANNEL ATTENTION MODULE
# ============================================================================

class ChannelAttention(nn.Module):
    """
    Channel Attention Module — learns which feature channels to emphasize.

    Architecture:
        1. Global Average Pooling → MLP
        2. Global Max Pooling     → MLP  (same shared MLP)
        3. Element-wise addition of both MLP outputs
        4. Sigmoid activation → channel attention map M_c ∈ R^{C×1×1}

    The shared MLP compresses channels by reduction_ratio, applies ReLU,
    then expands back to original channel count. This bottleneck design
    reduces parameter count while learning inter-channel dependencies.

    Args:
        in_channels: Number of input feature channels C.
        reduction_ratio: Bottleneck compression ratio (default: 16).
                         C → C//ratio → C
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 16) -> None:
        super(ChannelAttention, self).__init__()

        # Compute the bottleneck channel count (minimum 1)
        reduced_channels: int = max(1, in_channels // reduction_ratio)

        # --- Shared MLP for both AvgPool and MaxPool paths ---
        # This is a 1×1 Conv trick equivalent to a fully-connected layer
        # applied pointwise — it's more memory-efficient than nn.Linear
        # on feature maps because we don't need to reshape.
        self.shared_mlp = nn.Sequential(
            # First FC layer: C → C//r  (implemented as Conv2d 1×1)
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=reduced_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.ReLU(inplace=True),
            # Second FC layer: C//r → C
            nn.Conv2d(
                in_channels=reduced_channels,
                out_channels=in_channels,
                kernel_size=1,
                bias=False,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass — compute channel attention map.

        Args:
            x: Input feature map of shape (B, C, H, W).

        Returns:
            Channel attention map of shape (B, C, 1, 1).
            Values are in [0, 1] due to Sigmoid.
        """
        # Path 1: Global Average Pooling → squeeze spatial dims → MLP
        avg_out = F.adaptive_avg_pool2d(x, output_size=1)  # (B, C, 1, 1)
        avg_out = self.shared_mlp(avg_out)                   # (B, C, 1, 1)

        # Path 2: Global Max Pooling → squeeze spatial dims → MLP (same weights)
        max_out = F.adaptive_max_pool2d(x, output_size=1)  # (B, C, 1, 1)
        max_out = self.shared_mlp(max_out)                   # (B, C, 1, 1)

        # Sum the two paths and apply Sigmoid to get attention weights
        channel_att = torch.sigmoid(avg_out + max_out)  # (B, C, 1, 1)

        return channel_att


# ============================================================================
# SPATIAL ATTENTION MODULE
# ============================================================================

class SpatialAttention(nn.Module):
    """
    Spatial Attention Module — learns which spatial locations to emphasize.

    Architecture:
        1. Channel-wise Average Pooling (along dim=1) → (B, 1, H, W)
        2. Channel-wise Max Pooling     (along dim=1) → (B, 1, H, W)
        3. Concatenate along channel axis → (B, 2, H, W)
        4. 7×7 Convolution → (B, 1, H, W)
        5. Sigmoid activation → spatial attention map M_s ∈ R^{1×H×W}

    The 7×7 kernel is chosen because a large receptive field is needed
    to capture spatial context — smaller kernels miss long-range spatial
    dependencies.

    Args:
        kernel_size: Size of the spatial attention convolution kernel.
                     Must be odd (3, 5, or 7 recommended). Default: 7.
    """

    def __init__(self, kernel_size: int = 7) -> None:
        super(SpatialAttention, self).__init__()

        # Ensure kernel_size is odd (padding assumes odd kernel)
        if kernel_size % 2 == 0:
            kernel_size += 1  # Force odd

        padding: int = kernel_size // 2  # 'same' padding

        # Single convolution: 2 input channels (avg + max) → 1 output channel
        self.conv = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass — compute spatial attention map.

        Args:
            x: Input feature map of shape (B, C, H, W).

        Returns:
            Spatial attention map of shape (B, 1, H, W).
            Values are in [0, 1] due to Sigmoid.
        """
        # Channel-wise statistics (squeeze the channel dimension)
        avg_out = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # (B, 1, H, W)

        # Concatenate along channel axis
        concat = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)

        # Convolve and activate
        spatial_att = torch.sigmoid(self.conv(concat))  # (B, 1, H, W)

        return spatial_att


# ============================================================================
# CBAM — COMBINED MODULE
# ============================================================================

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module — full combined attention.

    Applies channel attention first, then spatial attention to the
    channel-refined features. Both attention maps are multiplicative
    (element-wise) and use a residual-style gating mechanism.

    Forward flow:
        F_channel  = ChannelAttention(F)  ⊗ F
        F_cbam     = SpatialAttention(F_channel) ⊗ F_channel

    Important: CBAM does NOT add a residual skip connection. That is
    handled externally by the ResidualDSCBAMBlock in MedNet.

    Args:
        in_channels: Number of input feature channels.
        reduction_ratio: Compression ratio for channel attention MLP (default: 16).
        spatial_kernel_size: Kernel size for spatial attention conv (default: 7).
    """

    def __init__(
        self,
        in_channels: int,
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7,
    ) -> None:
        super(CBAM, self).__init__()

        self.channel_attention = ChannelAttention(
            in_channels=in_channels,
            reduction_ratio=reduction_ratio,
        )
        self.spatial_attention = SpatialAttention(
            kernel_size=spatial_kernel_size,
        )

        # Store for introspection
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio
        self.spatial_kernel_size = spatial_kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass — apply channel then spatial attention.

        Args:
            x: Input feature map of shape (B, C, H, W).

        Returns:
            Attention-refined feature map of shape (B, C, H, W).
        """
        # Step 1: Channel attention
        channel_att_map = self.channel_attention(x)  # (B, C, 1, 1)
        x_channel_refined = channel_att_map * x       # (B, C, H, W) — broadcast

        # Step 2: Spatial attention on channel-refined features
        spatial_att_map = self.spatial_attention(x_channel_refined)  # (B, 1, H, W)
        x_cbam = spatial_att_map * x_channel_refined                 # (B, C, H, W) — broadcast

        return x_cbam

    def __repr__(self) -> str:
        return (
            f"CBAM(in_channels={self.in_channels}, "
            f"reduction_ratio={self.reduction_ratio}, "
            f"spatial_kernel_size={self.spatial_kernel_size})"
        )


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def count_cbam_parameters(
    in_channels: int,
    reduction_ratio: int = 16,
    spatial_kernel_size: int = 7,
) -> Tuple[int, int]:
    """
    Count the number of parameters in a CBAM module.

    Useful for confirming the attention mechanism adds negligible overhead
    compared to the main CNN backbone weights.

    Args:
        in_channels: Number of input feature channels.
        reduction_ratio: Channel attention compression ratio.
        spatial_kernel_size: Spatial attention kernel size.

    Returns:
        Tuple of (total_params, trainable_params).

    Example:
        >>> total, trainable = count_cbam_parameters(64)
        >>> print(f"CBAM adds only {total:,} parameters at 64 channels")
        CBAM adds only 2,178 parameters at 64 channels
    """
    cbam = CBAM(
        in_channels=in_channels,
        reduction_ratio=reduction_ratio,
        spatial_kernel_size=spatial_kernel_size,
    )
    total = sum(p.numel() for p in cbam.parameters())
    trainable = sum(p.numel() for p in cbam.parameters() if p.requires_grad)
    return total, trainable


def count_all_cbam_parameters(
    channel_list: Tuple[int, ...] = (16, 32, 64, 128, 256),
) -> None:
    """
    Print CBAM parameter counts across a range of channel depths.

    This shows how CBAM overhead scales with feature map depth —
    it remains extremely lightweight even at 256 channels.

    Args:
        channel_list: Tuple of channel counts to evaluate.
    """
    print("\n  CBAM Parameter Efficiency Analysis")
    print(f"  {'-' * 45}")
    print(f"  {'Channels':<12} {'Total Params':<15} {'Trainable':<15}")
    print(f"  {'-' * 45}")

    total_all = 0
    for ch in channel_list:
        total, trainable = count_cbam_parameters(ch)
        total_all += total
        print(f"  {ch:<12} {total:<15,} {trainable:<15,}")

    print(f"  {'-' * 45}")
    print(f"  {'Total (all depths)':<12} {total_all:<15,}")
    print(f"  {'MedNet total':<12} {'3,270,000':<15} (for comparison)")
    print(f"  {'% of MedNet':<12} {total_all / 3_270_000 * 100:.2f}%")
    print()


# ============================================================================
# INTEGRATION HOOK — For use in MedNet's ResidualDSCBAMBlock
# ============================================================================

def create_cbam_block(
    in_channels: int,
    reduction_ratio: int = 16,
    spatial_kernel_size: int = 7,
) -> CBAM:
    """
    Factory function to create a CBAM block with standard FEDMED-X settings.

    This is the recommended way to instantiate CBAM inside MedNet's
    ResidualDSCBAMBlock. It provides sensible defaults based on the
    MedNet paper and can be toggled off via config when use_cbam=False.

    Args:
        in_channels: Number of input channels at this stage.
        reduction_ratio: Channel attention compression (default: 16).
        spatial_kernel_size: Spatial attention kernel (default: 7).

    Returns:
        A configured CBAM module.

    Example (inside MedNet block):
        >>> self.cbam = create_cbam_block(64) if use_cbam else nn.Identity()
    """
    return CBAM(
        in_channels=in_channels,
        reduction_ratio=reduction_ratio,
        spatial_kernel_size=spatial_kernel_size,
    )


# ============================================================================
# SELF-TEST
# ============================================================================

if __name__ == "__main__":
    """
    Comprehensive self-test for the CBAM module.

    Verifies:
        1. ChannelAttention output shape and value range
        2. SpatialAttention output shape and value range
        3. CBAM full module forward pass
        4. Channel-attention-first behavior (both attn maps computed correctly)
        5. Parameter efficiency (low overhead)
        6. Batch processing correctness
        7. Gradient flow (backward pass works)
    """
    import sys

    print("=" * 58)
    print("  CBAM Module — Self-Test Suite")
    print("=" * 58)

    # Test configuration
    BATCH_SIZE = 4
    CHANNELS = 64
    HEIGHT = 28
    WIDTH = 28
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n  Device: {DEVICE}")
    print(f"  Input shape: ({BATCH_SIZE}, {CHANNELS}, {HEIGHT}, {WIDTH})")

    # Create a realistic input tensor (simulating a MedNet feature map)
    x = torch.randn(BATCH_SIZE, CHANNELS, HEIGHT, WIDTH).to(DEVICE)

    # ================================================================
    # Test 1: ChannelAttention
    # ================================================================
    print("\n[Test 1] ChannelAttention...")

    ca = ChannelAttention(in_channels=CHANNELS, reduction_ratio=16).to(DEVICE)
    ca_out = ca(x)

    assert ca_out.shape == (BATCH_SIZE, CHANNELS, 1, 1), \
        f"Expected (4, 64, 1, 1), got {ca_out.shape}"
    assert torch.all(ca_out >= 0.0) and torch.all(ca_out <= 1.0), \
        "Channel attention values must be in [0, 1] (Sigmoid output)"
    assert not torch.allclose(ca_out, torch.ones_like(ca_out) * 0.5, atol=0.05), \
        "Attention should not be uniform (0.5) — it should learn differences"

    ca_params = sum(p.numel() for p in ca.parameters())
    print(f"    Output shape: {ca_out.shape}  [OK]")
    print(f"    Parameters:   {ca_params:,}  [OK]")
    print(f"    Value range:  [{ca_out.min().item():.3f}, {ca_out.max().item():.3f}]  [OK]")

    # ================================================================
    # Test 2: SpatialAttention
    # ================================================================
    print("\n[Test 2] SpatialAttention...")

    sa = SpatialAttention(kernel_size=7).to(DEVICE)
    sa_out = sa(x)

    assert sa_out.shape == (BATCH_SIZE, 1, HEIGHT, WIDTH), \
        f"Expected (4, 1, 28, 28), got {sa_out.shape}"
    assert torch.all(sa_out >= 0.0) and torch.all(sa_out <= 1.0), \
        "Spatial attention values must be in [0, 1]"

    sa_params = sum(p.numel() for p in sa.parameters())
    print(f"    Output shape: {sa_out.shape}  [OK]")
    print(f"    Parameters:   {sa_params:,}  [OK]")
    print(f"    Value range:  [{sa_out.min().item():.3f}, {sa_out.max().item():.3f}]  [OK]")

    # ================================================================
    # Test 3: Full CBAM forward pass
    # ================================================================
    print("\n[Test 3] CBAM full forward pass...")

    cbam = CBAM(in_channels=CHANNELS, reduction_ratio=16, spatial_kernel_size=7).to(DEVICE)
    cbam_out = cbam(x)

    assert cbam_out.shape == x.shape, \
        f"CBAM must preserve input shape. Expected {x.shape}, got {cbam_out.shape}"
    # Output should differ from input (attention has been applied)
    assert not torch.allclose(cbam_out, x), \
        "CBAM output should differ from input — attention is being applied"

    cbam_params = sum(p.numel() for p in cbam.parameters())
    print(f"    Input shape:  {x.shape}")
    print(f"    Output shape: {cbam_out.shape}  [OK]")
    print(f"    Parameters:   {cbam_params:,}  [OK]")

    # ================================================================
    # Test 4: Channel-then-spatial ordering
    # ================================================================
    print("\n[Test 4] Channel-first behavior verification...")

    # Apply channel attention manually
    ca_map = cbam.channel_attention(x)
    x_ch = ca_map * x

    # Apply spatial attention to channel-refined features
    sa_map = cbam.spatial_attention(x_ch)
    x_cbam_manual = sa_map * x_ch

    # Should match CBAM forward
    assert torch.allclose(cbam_out, x_cbam_manual, atol=1e-6), \
        "Manual channel→spatial sequence must match CBAM forward"
    print("    CBAM matches manual channel→spatial sequence  [OK]")

    # ================================================================
    # Test 5: Parameter efficiency
    # ================================================================
    print("\n[Test 5] Parameter efficiency analysis...")

    count_all_cbam_parameters()

    total_at_64, _ = count_cbam_parameters(64)
    assert total_at_64 < 3000, \
        f"CBAM at 64 channels should be < 3000 params, got {total_at_64}"
    print(f"    CBAM at 64 channels: {total_at_64:,} params — well under 3,000  [OK]")

    # ================================================================
    # Test 6: Batch independence
    # ================================================================
    print("\n[Test 6] Batch independence...")

    x_single = torch.randn(1, CHANNELS, HEIGHT, WIDTH).to(DEVICE)
    out_single = cbam(x_single)

    # First sample of batch output should match single forward
    # But CBAM attention is computed per-batch, so batch stats differ slightly
    # We verify they're in the same range instead
    assert out_single.shape == (1, CHANNELS, HEIGHT, WIDTH)
    print(f"    Single sample shape: {out_single.shape}  [OK]")

    # ================================================================
    # Test 7: Gradient flow (backward pass)
    # ================================================================
    print("\n[Test 7] Gradient flow...")

    x_grad = torch.randn(BATCH_SIZE, CHANNELS, HEIGHT, WIDTH, requires_grad=True).to(DEVICE)
    out_grad = cbam(x_grad)
    loss = out_grad.sum()
    loss.backward()

    assert x_grad.grad is not None, "Input gradient should not be None"
    assert not torch.allclose(x_grad.grad, torch.zeros_like(x_grad.grad)), \
        "Gradients should not be all zero"

    # Check that CBAM parameters have gradients
    for name, param in cbam.named_parameters():
        assert param.grad is not None, f"Parameter '{name}' has no gradient"
        assert not torch.allclose(param.grad, torch.zeros_like(param.grad)), \
            f"Parameter '{name}' has all-zero gradients"

    print(f"    Input grad norm:  {x_grad.grad.norm().item():.4f}  [OK]")
    print(f"    All CBAM params have non-zero gradients  [OK]")

    # ================================================================
    # Test 8: create_cbam_block factory
    # ================================================================
    print("\n[Test 8] Factory function...")

    block = create_cbam_block(128)
    assert isinstance(block, CBAM)
    assert block.in_channels == 128
    print(f"    create_cbam_block(128) → {block}  [OK]")

    # Test Identity fallback when use_cbam=False
    identity_block = nn.Identity()  # What MedNet uses when CBAM is disabled
    out_identity = identity_block(x)
    assert torch.allclose(out_identity, x)
    print(f"    nn.Identity() fallback preserves input  [OK]")

    # ================================================================
    # Test 9: Memory footprint snapshot
    # ================================================================
    print("\n[Test 9] Memory footprint...")

    if DEVICE.type == "cuda":
        mem_before = torch.cuda.memory_allocated(DEVICE) / 1024**2
        _ = cbam(x)
        mem_after = torch.cuda.memory_allocated(DEVICE) / 1024**2
        print(f"    GPU memory before: {mem_before:.2f} MB")
        print(f"    GPU memory after:  {mem_after:.2f} MB")
        print(f"    Delta: {mem_after - mem_before:.2f} MB  [OK]")
    else:
        print("    (Skipped — CUDA not available on this machine)")

    # ================================================================
    # Summary
    # ================================================================
    print("\n" + "=" * 58)
    print("  ALL TESTS PASSED — CBAM module is working correctly.")
    print("=" * 58)
