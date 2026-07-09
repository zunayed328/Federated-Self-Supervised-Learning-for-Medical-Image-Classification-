"""
Focal Loss — Class-Imbalanced Medical Image Classification
============================================================
Implements Focal Loss (Lin et al., ICCV 2017) for handling severe
class imbalance in MedMNIST medical imaging datasets.

Why Focal Loss for Medical Imaging:
    - PneumoniaMNIST: 72.97% Pneumonia vs 27.03% Normal
      → Standard CrossEntropy biases toward majority class
    - DermaMNIST: 66.9% NV class dominates 6 other lesion types
      → Rare melanoma samples get drowned out by common nevi
    - BloodMNIST: 8 cell types with uneven distribution
      → Minority cell types critically important for diagnosis

How Focal Loss Works:
    Standard CE:  CE(p_t) = -log(p_t)
    Focal Loss:   FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    The (1 - p_t)^γ term down-weights easy examples:
    - Well-classified example (p_t ≈ 0.9): (1-0.9)^2 = 0.01  → 99% loss reduction
    - Hard example         (p_t ≈ 0.1): (1-0.1)^2 = 0.81  → 19% loss reduction
    → Model focuses its learning on the challenging, misclassified samples.

Reference:
    Lin, T.Y., Goyal, P., Girshick, R., He, K., & Dollar, P. (2017).
    "Focal Loss for Dense Object Detection." ICCV 2017.
    https://arxiv.org/abs/1708.02002

Author:  Mohammad Zunayed
Course:  CSE 498A Capstone Project — BUBT
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, List


# ============================================================================
# CLASS WEIGHT COMPUTATION
# ============================================================================

def compute_class_weights(
    labels: torch.Tensor,
    num_classes: int,
    method: str = "inverse_frequency",
) -> torch.Tensor:
    """
    Compute per-class weights from label distribution.

    Higher weights are assigned to minority classes so the loss function
    penalizes their misclassification more heavily.

    Methods:
        - "inverse_frequency": weight_c = total_samples / (num_classes * count_c)
          Minority classes get larger weights.
        - "balanced":           weight_c = 1 / count_c
          Pure inverse of class count.
        - "effective_samples":  weight_c = (1 - beta) / (1 - beta^count_c)
          Beta-smoothing to avoid extreme weights for tiny classes.

    Args:
        labels: 1D tensor of integer class labels, shape (N,).
        num_classes: Total number of classes.
        method: Weighting method (see above).

    Returns:
        Tensor of shape (num_classes,) with per-class weights.

    Example:
        >>> labels = torch.tensor([0, 0, 0, 1, 2])  # 3x class 0, 1x class 1, 1x class 2
        >>> w = compute_class_weights(labels, num_classes=3)
        >>> print(w)
        tensor([0.5556, 1.6667, 1.6667])
    """
    if labels.dim() != 1:
        raise ValueError(f"labels must be 1D, got shape {labels.shape}")

    # Count occurrences of each class
    counts = torch.bincount(labels.long(), minlength=num_classes).float()
    total = labels.numel()

    # Replace zeros with 1 to avoid division by zero
    counts = counts.clamp(min=1)

    if method == "inverse_frequency":
        # weight_c = N / (C * count_c)
        weights = total / (num_classes * counts)
    elif method == "balanced":
        # weight_c = 1 / count_c
        weights = 1.0 / counts
    elif method == "effective_samples":
        # weight_c = (1 - beta) / (1 - beta^count_c)
        beta = 0.9999  # Close to 1 for smooth effective sample weighting
        weights = (1.0 - beta) / (1.0 - beta ** counts)
    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            f"Choose 'inverse_frequency', 'balanced', or 'effective_samples'."
        )

    # Normalize so that mean weight = 1.0 (keeps overall loss scale stable)
    weights = weights / weights.mean()

    return weights


# ============================================================================
# BINARY FOCAL LOSS
# ============================================================================

class BinaryFocalLoss(nn.Module):
    """
    Focal Loss for binary classification tasks (e.g., PneumoniaMNIST).

    Uses BCEWithLogits loss internally for numerical stability —
    the sigmoid is fused with the binary cross-entropy computation.

    Formula:
        FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Where p_t = sigmoid(logit) for the positive class, and (1 - p_t)
    for the negative class.

    Args:
        gamma: Focusing parameter. γ=0 recovers standard BCE loss.
               Higher γ = stronger focus on hard examples (default: 2.0).
        alpha: Weight for positive class. float in [0, 1].
               alpha > 0.5 → emphasize positive class (e.g., pneumonia).
               If None, no class weighting.
        reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[float] = None,
        reduction: str = "mean",
    ) -> None:
        super(BinaryFocalLoss, self).__init__()

        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")

        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute binary focal loss.

        Args:
            inputs: Raw logits of shape (N, 1) or (N,).
                    NOT sigmoid-activated — BCEWithLogits handles that.
            targets: Ground truth labels of shape (N, 1) or (N,).
                     Float tensor with values 0.0 or 1.0.

        Returns:
            Scalar loss if reduction='mean' or 'sum',
            else per-sample losses of shape (N,).
        """
        # --- Compute standard BCE loss (per sample, unreduced) ---
        # BCEWithLogitsLoss(reduction='none') returns (N, *) matching input shape
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction="none"
        )

        # --- Compute p_t: probability of the CORRECT class ---
        # p_t = p  if target=1,  else 1-p
        # Step 1: get probabilities via sigmoid
        p = torch.sigmoid(inputs)

        # Step 2: p_t = p * target + (1-p) * (1-target)
        # When target=1: p_t = p
        # When target=0: p_t = 1-p
        p_t = p * targets + (1 - p) * (1 - targets)

        # --- Apply focal modulation: (1 - p_t)^gamma ---
        focal_weight = (1.0 - p_t).pow(self.gamma)

        # --- Apply alpha class weighting for positive class ---
        if self.alpha is not None:
            # alpha_t = alpha if target=1, else 1-alpha
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            focal_weight = alpha_t * focal_weight

        # --- Combine: FL = focal_weight * BCE ---
        fl_loss = focal_weight * bce_loss

        # --- Apply reduction ---
        if self.reduction == "mean":
            return fl_loss.mean()
        elif self.reduction == "sum":
            return fl_loss.sum()
        else:
            return fl_loss  # 'none'

    def __repr__(self) -> str:
        return (
            f"BinaryFocalLoss(gamma={self.gamma}, alpha={self.alpha}, "
            f"reduction='{self.reduction}')"
        )


# ============================================================================
# MULTI-CLASS FOCAL LOSS
# ============================================================================

class MultiClassFocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification (e.g., DermaMNIST 7-class,
    BloodMNIST 8-class).

    Uses log_softmax internally for numerical stability.

    Formula:
        FL = -α_c * (1 - p_t)^γ * log(p_t)

    Where p_t = softmax(logits)[target_class] for each sample.

    Args:
        gamma: Focusing parameter (default: 2.0).
        alpha: Per-class weights.
               - None: no class weighting.
               - Tensor of shape (num_classes,): per-class alpha.
               - List[float]: converted to tensor internally.
        reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[torch.Tensor, List[float]]] = None,
        reduction: str = "mean",
    ) -> None:
        super(MultiClassFocalLoss, self).__init__()

        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")

        self.gamma = gamma
        self.reduction = reduction

        # --- Normalize and store alpha ---
        if alpha is not None:
            if isinstance(alpha, list):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            # Register as buffer so it moves to GPU with model.to()
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute multi-class focal loss.

        Args:
            inputs: Raw logits of shape (N, C).
                    NOT softmax-activated — we apply log_softmax internally.
            targets: Ground truth class indices of shape (N,).
                     LongTensor with values in [0, C-1].

        Returns:
            Scalar loss if reduction='mean' or 'sum',
            else per-sample losses of shape (N,).
        """
        num_classes = inputs.size(1)

        # --- Step 1: log probabilities via log_softmax ---
        # log_softmax is numerically stable for focal loss computation
        log_p = F.log_softmax(inputs, dim=1)  # (N, C)

        # --- Step 2: probabilities via softmax ---
        p = torch.exp(log_p)  # (N, C)

        # --- Step 3: CE loss per sample (negative log-likelihood) ---
        # Gather the log probability of the TRUE class for each sample
        ce_loss = -log_p.gather(1, targets.unsqueeze(1)).squeeze(1)  # (N,)

        # --- Step 4: p_t = softmax probability of the TRUE class ---
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)  # (N,)

        # --- Step 5: focal modulation (1 - p_t)^gamma ---
        focal_weight = (1.0 - p_t).pow(self.gamma)  # (N,)

        # --- Step 6: alpha_t for each sample's class ---
        if self.alpha is not None:
            # Gather alpha for the true class of each sample
            alpha_t = self.alpha.gather(0, targets)  # (N,)
            focal_weight = alpha_t * focal_weight

        # --- Step 7: FL = focal_weight * CE (per sample) ---
        # Note: ce_loss is already -log(p_t), so this is the full FL
        fl_loss = focal_weight * ce_loss  # (N,)

        # --- Step 8: reduction ---
        if self.reduction == "mean":
            return fl_loss.mean()
        elif self.reduction == "sum":
            return fl_loss.sum()
        else:
            return fl_loss  # 'none'

    def __repr__(self) -> str:
        alpha_str = "None" if self.alpha is None else f"Tensor(shape={self.alpha.shape})"
        return (
            f"MultiClassFocalLoss(gamma={self.gamma}, alpha={alpha_str}, "
            f"reduction='{self.reduction}')"
        )


# ============================================================================
# UNIFIED FOCAL LOSS (auto-selects binary vs multi-class)
# ============================================================================

class FocalLoss(nn.Module):
    """
    Unified Focal Loss — automatically selects Binary or MultiClass variant.

    This is a convenience wrapper for use in training loops where you
    don't want to manually choose between binary and multi-class focal loss.
    Set num_classes to 2 for binary, or >2 for multi-class.

    Args:
        num_classes: Number of output classes (2 for binary, >2 for multi-class).
        gamma: Focusing parameter (default: 2.0).
        alpha: Class weights (float for binary, tensor/list for multi-class).
        reduction: 'mean', 'sum', or 'none'.

    Example:
        >>> # Binary (PneumoniaMNIST): auto-uses BinaryFocalLoss
        >>> loss_fn = FocalLoss(num_classes=2, gamma=2.0, alpha=0.75)
        >>>
        >>> # Multi-class (BloodMNIST 8 classes): auto-uses MultiClassFocalLoss
        >>> loss_fn = FocalLoss(num_classes=8, gamma=2.0)
    """

    def __init__(
        self,
        num_classes: int,
        gamma: float = 2.0,
        alpha: Optional[Union[float, torch.Tensor, List[float]]] = None,
        reduction: str = "mean",
    ) -> None:
        super(FocalLoss, self).__init__()

        self.num_classes = num_classes
        self.gamma = gamma
        self.reduction = reduction

        if num_classes == 2:
            # Binary: alpha should be a float (or None)
            if alpha is not None and not isinstance(alpha, (float, int)):
                # For binary, convert tensor/list alpha to single float
                # Use the positive class (index 1) weight
                if isinstance(alpha, list):
                    alpha = float(alpha[1]) if len(alpha) > 1 else float(alpha[0])
                elif isinstance(alpha, torch.Tensor):
                    alpha = float(alpha[1].item()) if alpha.numel() > 1 else float(alpha[0].item())
            self.loss_fn = BinaryFocalLoss(
                gamma=gamma,
                alpha=alpha,
                reduction=reduction,
            )
        else:
            # Multi-class
            self.loss_fn = MultiClassFocalLoss(
                gamma=gamma,
                alpha=alpha,
                reduction=reduction,
            )

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss (dispatches to binary or multi-class variant).

        Args:
            inputs: Raw logits of shape (N, num_classes).
            targets: For binary: float tensor (N, 1) or (N,) with 0/1 values.
                     For multi-class: long tensor (N,) with class indices.

        Returns:
            Scalar or per-sample loss tensor.
        """
        return self.loss_fn(inputs, targets)

    def __repr__(self) -> str:
        return (
            f"FocalLoss(num_classes={self.num_classes}, gamma={self.gamma}, "
            f"reduction='{self.reduction}', variant={type(self.loss_fn).__name__})"
        )


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def get_focal_loss(
    num_classes: int,
    gamma: float = 2.0,
    alpha: Optional[Union[float, torch.Tensor, List[float]]] = None,
    reduction: str = "mean",
) -> FocalLoss:
    """
    Factory function — returns the correct FocalLoss variant.

    This is the recommended entry point for FEDMED-X training pipelines.
    It auto-selects BinaryFocalLoss for binary tasks and MultiClassFocalLoss
    for multi-class tasks.

    Args:
        num_classes: Number of output classes.
        gamma: Focusing parameter (default: 2.0).
        alpha: Class weights (float for binary, tensor/list for multi-class).
        reduction: 'mean', 'sum', or 'none'.

    Returns:
        FocalLoss instance configured for the given number of classes.

    Example:
        >>> # For PneumoniaMNIST (binary):
        >>> loss_fn = get_focal_loss(num_classes=2, gamma=2.0, alpha=0.75)
        >>>
        >>> # For DermaMNIST (7-class, with per-class weights):
        >>> weights = [0.5, 1.0, 2.0, 1.5, 1.0, 3.0, 1.0]
        >>> loss_fn = get_focal_loss(num_classes=7, gamma=2.0, alpha=weights)
    """
    return FocalLoss(
        num_classes=num_classes,
        gamma=gamma,
        alpha=alpha,
        reduction=reduction,
    )


# ============================================================================
# SELF-TEST — Works in Google Colab (self-contained, no file imports)
# ============================================================================

if __name__ == "__main__":
    """
    Comprehensive self-test for FocalLoss.

    Designed to run in Google Colab or local Python environment.
    No external file imports — everything is self-contained.

    Tests:
        1. BinaryFocalLoss on imbalanced PneumoniaMNIST-like data
        2. MultiClassFocalLoss on 7-class DermaMNIST-like data
        3. FocalLoss vs CrossEntropy comparison (Focal should outperform on minority)
        4. alpha weighting effect
        5. gamma effect (gamma=0 → equals CE)
        6. Gradient flow verification
        7. compute_class_weights utility
        8. get_focal_loss factory function
        9. Edge cases: perfect predictions, worst predictions
    """
    import math

    # Device selection (works on Colab GPU or local CPU)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 62)
    print("  FOCAL LOSS — Self-Test Suite")
    print(f"  Device: {DEVICE}")
    print("=" * 62)

    # ================================================================
    # Test 1: BinaryFocalLoss — PneumoniaMNIST-like imbalanced data
    # ================================================================
    print("\n[Test 1] BinaryFocalLoss on imbalanced binary data...")

    torch.manual_seed(42)

    # Simulate: 73% Pneumonia (class 1), 27% Normal (class 0)
    batch_size = 32
    num_positive = int(batch_size * 0.73)  # 23 pneumonia
    num_negative = batch_size - num_positive  # 9 normal

    targets = torch.cat([
        torch.ones(num_positive),
        torch.zeros(num_negative),
    ]).unsqueeze(1).to(DEVICE)  # (32, 1)

    # Model predictions: biased toward positive (simulating lazy classifier)
    # Well-predicted positives (logit ≈ 2 → p ≈ 0.88)
    # Poorly-predicted negatives (logit ≈ 1 → p ≈ 0.73 for positive → misclassified)
    inputs = torch.cat([
        torch.full((num_positive, 1), 2.0),  # High logit → confident positive ✓
        torch.full((num_negative, 1), 1.5),  # Still positive logit → wrong for class 0 ✗
    ]).to(DEVICE)

    # Standard BCE
    bce_loss_fn = nn.BCEWithLogitsLoss()
    bce_val = bce_loss_fn(inputs, targets).item()

    # Binary Focal Loss (gamma=2, no alpha)
    focal_loss_fn = BinaryFocalLoss(gamma=2.0, alpha=None)
    focal_val = focal_loss_fn(inputs, targets).item()

    # Focal Loss should be LOWER than BCE on easy positives (they're correct)
    # but the ratio shows focal's down-weighting effect
    print(f"    BCE Loss:              {bce_val:.4f}")
    print(f"    BinaryFocalLoss (γ=2):  {focal_val:.4f}")
    print(f"    Ratio (FL/BCE):         {focal_val / bce_val:.4f}")
    print(f"    Down-weighting:         {(1 - focal_val / bce_val) * 100:.1f}% reduction")
    print("    [OK]")

    # ================================================================
    # Test 2: Alpha weighting — emphasizing minority class
    # ================================================================
    print("\n[Test 2] Alpha weighting for minority class...")

    # With alpha=0.75: heavily penalize missing pneumonia (minority here is actually
    # normal at 27%, so we set alpha lower to focus on normal class)
    focal_alpha_high = BinaryFocalLoss(gamma=2.0, alpha=0.25)  # Focus on class 0 (normal)
    focal_alpha_low = BinaryFocalLoss(gamma=2.0, alpha=0.75)   # Focus on class 1 (pneumonia)

    val_high = focal_alpha_high(inputs, targets).item()
    val_low = focal_alpha_low(inputs, targets).item()

    print(f"    alpha=0.25 (focus on negatives):  {val_high:.4f}")
    print(f"    alpha=0.75 (focus on positives):  {val_low:.4f}")
    # alpha=0.25 should give HIGHER loss because negatives are misclassified
    assert val_high > val_low, "Higher alpha on misclassified class should increase loss"
    print("    [OK] — alpha correctly modulates per-class importance")

    # ================================================================
    # Test 3: MultiClassFocalLoss — 7-class DermaMNIST-like data
    # ================================================================
    print("\n[Test 3] MultiClassFocalLoss on 7-class imbalanced data...")

    num_classes = 7
    batch_size_mc = 50

    # Simulate severe class imbalance (like DermaMNIST: 67% NV, rest distributed)
    class_counts = [34, 5, 3, 2, 3, 2, 1]  # 34 NV, others tiny
    targets_mc = torch.cat([
        torch.full((count,), i, dtype=torch.long)
        for i, count in enumerate(class_counts)
    ]).to(DEVICE)  # (50,)
    # Shuffle
    targets_mc = targets_mc[torch.randperm(batch_size_mc)]

    # Simulate logits: reasonable for majority, poor for minority
    torch.manual_seed(123)
    inputs_mc = torch.randn(batch_size_mc, num_classes, device=DEVICE)
    # Bias toward class 0 (majority) — add 3.0 to class 0 logit
    inputs_mc[:, 0] += 3.0

    # Standard CrossEntropy
    ce_fn = nn.CrossEntropyLoss()
    ce_val = ce_fn(inputs_mc, targets_mc).item()

    # MultiClass Focal Loss (no alpha)
    mc_focal_fn = MultiClassFocalLoss(gamma=2.0, alpha=None)
    mc_focal_val = mc_focal_fn(inputs_mc, targets_mc).item()

    print(f"    CrossEntropy:              {ce_val:.4f}")
    print(f"    MultiClassFocalLoss (γ=2):  {mc_focal_val:.4f}")
    print(f"    Ratio (FL/CE):              {mc_focal_val / ce_val:.4f}")
    print("    [OK]")

    # ================================================================
    # Test 4: Focal Loss reduces minority class error
    # ================================================================
    print("\n[Test 4] Focal Loss improves minority class handling...")

    # Create a scenario where model is bad at minority class
    # inputs_mc already biased toward class 0

    # Compute per-class loss with CE
    with torch.no_grad():
        ce_per_sample = F.cross_entropy(inputs_mc, targets_mc, reduction="none")

    # Compute per-class loss with Focal
    with torch.no_grad():
        fl_per_sample = mc_focal_fn(inputs_mc, targets_mc)

    # Average loss for majority (class 0) vs minority (classes 1-6)
    mask_majority = targets_mc == 0
    mask_minority = targets_mc != 0

    ce_majority = ce_per_sample[mask_majority].mean().item()
    ce_minority = ce_per_sample[mask_minority].mean().item()
    fl_majority = fl_per_sample[mask_majority].mean().item()
    fl_minority = fl_per_sample[mask_minority].mean().item()

    print(f"    CrossEntropy — Majority: {ce_majority:.4f}  Minority: {ce_minority:.4f}")
    print(f"    Focal Loss   — Majority: {fl_majority:.4f}  Minority: {fl_minority:.4f}")

    # Focal Loss should reduce majority-class loss MORE than minority-class loss
    # (because well-classified majority examples get down-weighted heavily)
    ce_ratio = ce_minority / max(ce_majority, 1e-8)
    fl_ratio = fl_minority / max(fl_majority, 1e-8)
    print(f"    Minority/Majority ratio — CE: {ce_ratio:.2f}x  FL: {fl_ratio:.2f}x")
    # FL should have a HIGHER minority/majority ratio than CE
    # (meaning minority loss is relatively larger → model will focus on it)
    assert fl_ratio > ce_ratio, (
        f"Focal Loss should increase minority/majority loss ratio. "
        f"CE: {ce_ratio:.2f}, FL: {fl_ratio:.2f}"
    )
    print("    [OK] — Focal Loss amplifies minority class signal")

    # ================================================================
    # Test 5: Gamma effect — gamma=0 recovers CrossEntropy
    # ================================================================
    print("\n[Test 5] Gamma=0 recovers standard CrossEntropy...")

    mc_focal_g0 = MultiClassFocalLoss(gamma=0.0, alpha=None)
    fl_g0_val = mc_focal_g0(inputs_mc, targets_mc).item()

    # Should be very close to CE (numeric differences from log_softmax vs softmax path)
    print(f"    CrossEntropy:                {ce_val:.6f}")
    print(f"    FocalLoss (γ=0):             {fl_g0_val:.6f}")
    print(f"    Absolute difference:         {abs(ce_val - fl_g0_val):.6f}")
    assert abs(ce_val - fl_g0_val) < 1e-4, \
        f"γ=0 FocalLoss should ~equal CrossEntropy, diff={abs(ce_val - fl_g0_val):.6f}"
    print("    [OK] — γ=0 matches CrossEntropy within tolerance")

    # ================================================================
    # Test 6: Gradient flow
    # ================================================================
    print("\n[Test 6] Gradient flow verification...")

    # Create model with a simple linear layer (trainable)
    linear = nn.Linear(10, num_classes).to(DEVICE)

    # Input that requires grad (create on device directly)
    x_grad = torch.randn(
        batch_size_mc, 10,
        device=DEVICE,
        requires_grad=True,
    )
    targets_grad = torch.randint(0, num_classes, (batch_size_mc,), device=DEVICE)

    # Forward through model
    logits = linear(x_grad)

    # Loss
    loss_fn_grad = MultiClassFocalLoss(gamma=2.0, alpha=None)
    loss = loss_fn_grad(logits, targets_grad)
    loss.backward()

    # Check gradients
    assert x_grad.grad is not None, "Input gradient is None"
    assert not torch.allclose(x_grad.grad, torch.zeros_like(x_grad.grad)), \
        "Input gradients are all zero"

    # Check linear layer gradients
    for name, param in linear.named_parameters():
        assert param.grad is not None, f"Parameter '{name}' gradient is None"
        assert not torch.allclose(param.grad, torch.zeros_like(param.grad)), \
            f"Parameter '{name}' gradients are all zero"

    print(f"    Input gradient norm:  {x_grad.grad.norm().item():.6f}")
    print(f"    Weight gradient norm: {linear.weight.grad.norm().item():.6f}")
    print(f"    Bias gradient norm:   {linear.bias.grad.norm().item():.6f}")
    print("    [OK] — Gradients flow correctly through Focal Loss")

    # ================================================================
    # Test 7: compute_class_weights
    # ================================================================
    print("\n[Test 7] compute_class_weights()...")

    # Simulated label distribution from DermaMNIST
    labels_derm = torch.tensor([0]*67 + [1]*10 + [2]*8 + [3]*5 + [4]*5 + [5]*3 + [6]*2)
    weights_if = compute_class_weights(labels_derm, num_classes=7, method="inverse_frequency")
    weights_bal = compute_class_weights(labels_derm, num_classes=7, method="balanced")

    print(f"    Class distribution: {torch.bincount(labels_derm, minlength=7).tolist()}")
    print(f"    Inverse frequency weights: {[f'{w:.3f}' for w in weights_if.tolist()]}")
    print(f"    Balanced weights:          {[f'{w:.3f}' for w in weights_bal.tolist()]}")
    # Minority classes should have higher weights
    assert weights_if[6] > weights_if[0], "Minority class should have higher weight"
    print("    [OK] — Minority classes assigned higher weights")

    # ================================================================
    # Test 8: FocalLoss unified class + get_focal_loss factory
    # ================================================================
    print("\n[Test 8] FocalLoss unified class & factory function...")

    # Binary via unified
    fl_bin = FocalLoss(num_classes=2, gamma=2.0, alpha=0.75)
    assert isinstance(fl_bin.loss_fn, BinaryFocalLoss)
    print(f"    Binary:  {fl_bin}")

    # Multi-class via unified
    fl_mc = FocalLoss(num_classes=7, gamma=2.0)
    assert isinstance(fl_mc.loss_fn, MultiClassFocalLoss)
    print(f"    7-class: {fl_mc}")

    # Factory function
    fl_factory_bin = get_focal_loss(num_classes=2, gamma=2.0, alpha=0.75)
    fl_factory_mc = get_focal_loss(num_classes=8, gamma=2.0)
    assert isinstance(fl_factory_bin.loss_fn, BinaryFocalLoss)
    assert isinstance(fl_factory_mc.loss_fn, MultiClassFocalLoss)
    print(f"    Factory binary:  {fl_factory_bin}")
    print(f"    Factory 8-class: {fl_factory_mc}")
    print("    [OK]")

    # ================================================================
    # Test 9: Edge cases — perfect predictions, worst predictions
    # ================================================================
    print("\n[Test 9] Edge cases...")

    # Multi-class perfect prediction → very low loss
    perfect_logits = torch.zeros(4, 3, device=DEVICE)
    perfect_logits[0, 0] = 100.0  # Sample 0 → confident class 0
    perfect_logits[1, 1] = 100.0  # Sample 1 → confident class 1
    perfect_logits[2, 2] = 100.0  # Sample 2 → confident class 2
    perfect_logits[3, 0] = 100.0  # Sample 3 → confident class 0
    perfect_targets = torch.tensor([0, 1, 2, 0], device=DEVICE)

    perfect_loss = mc_focal_fn(perfect_logits, perfect_targets).item()
    print(f"    Perfect predictions — loss: {perfect_loss:.8f}")
    assert perfect_loss < 0.001, f"Perfect prediction loss should be near 0, got {perfect_loss:.6f}"

    # Worst prediction (uniform logits → no confidence) → higher loss
    uniform_logits = torch.zeros(4, 3, device=DEVICE)
    uniform_targets = torch.tensor([0, 1, 2, 0], device=DEVICE)
    uniform_loss = mc_focal_fn(uniform_logits, uniform_targets).item()
    print(f"    Uniform (uncertain)  — loss: {uniform_loss:.4f}")
    assert uniform_loss > perfect_loss, "Uncertain prediction should have higher loss"

    # Worst prediction (confident wrong) → highest loss
    wrong_logits = torch.zeros(4, 3, device=DEVICE)
    wrong_logits[0, 0] = -100.0  # Confident NOT class 0 — wrong since target is 0
    wrong_logits[0, 1] = 100.0   # Confident class 1 — wrong
    wrong_logits[2, 0] = 100.0   # Confident class 0 — correct for sample 2
    wrong_logits[3, 2] = 100.0   # Confident class 2 — wrong for sample 3
    wrong_targets = torch.tensor([0, 0, 0, 0], device=DEVICE)

    wrong_loss = mc_focal_fn(wrong_logits, wrong_targets).item()
    print(f"    Confident wrong       — loss: {wrong_loss:.4f}")
    assert wrong_loss > uniform_loss, \
        f"Confidently wrong should be highest loss. Wrong: {wrong_loss:.4f}, Uniform: {uniform_loss:.4f}"

    print("    [OK] — Edge cases behave correctly")

    # ================================================================
    # Test 10: Reduction modes
    # ================================================================
    print("\n[Test 10] Reduction modes...")

    fl_mean = MultiClassFocalLoss(gamma=2.0, reduction="mean")
    fl_sum = MultiClassFocalLoss(gamma=2.0, reduction="sum")
    fl_none = MultiClassFocalLoss(gamma=2.0, reduction="none")

    loss_mean = fl_mean(inputs_mc, targets_mc)
    loss_sum = fl_sum(inputs_mc, targets_mc)
    loss_none = fl_none(inputs_mc, targets_mc)

    print(f"    Mean:  {loss_mean.item():.4f}")
    print(f"    Sum:   {loss_sum.item():.4f}")
    print(f"    None:  shape={loss_none.shape}, mean={loss_none.mean().item():.4f}")

    # sum / batch_size should ≈ mean
    assert abs(loss_sum.item() / batch_size_mc - loss_mean.item()) < 1e-4
    assert loss_none.shape == (batch_size_mc,)
    print("    [OK] — Reduction modes consistent")

    # ================================================================
    # Final summary
    # ================================================================
    print("\n" + "=" * 62)
    print("  ALL 10 TESTS PASSED — FocalLoss is working correctly.")
    print("=" * 62)
