"""
FEDMED-X Models Package

Neural network architectures for medical image classification
in federated learning settings, optimized for edge deployment
on NVIDIA Jetson Nano.

Modules:
    cbam        — Convolutional Block Attention Module
    mednet      — MedNet: Lightweight attention-augmented CNN backbone
    focal_loss  — Focal Loss for class-imbalanced medical datasets
"""

from src.models.cbam import (
    ChannelAttention,
    SpatialAttention,
    CBAM,
    count_cbam_parameters,
    count_all_cbam_parameters,
    create_cbam_block,
)

from src.models.focal_loss import (
    BinaryFocalLoss,
    MultiClassFocalLoss,
    FocalLoss,
    compute_class_weights,
    get_focal_loss,
)

from src.models.mednet import (
    DepthwiseSeparableConv,
    ResidualDSCBAMBlock,
    MedNet,
    create_mednet_pneumonia,
    create_mednet_derma,
    create_mednet_blood,
    count_mednet_parameters,
    get_model_size_mb,
    print_model_summary,
)

__all__ = [
    # CBAM
    "ChannelAttention",
    "SpatialAttention",
    "CBAM",
    "count_cbam_parameters",
    "count_all_cbam_parameters",
    "create_cbam_block",
    # Focal Loss
    "BinaryFocalLoss",
    "MultiClassFocalLoss",
    "FocalLoss",
    "compute_class_weights",
    "get_focal_loss",
    # MedNet
    "DepthwiseSeparableConv",
    "ResidualDSCBAMBlock",
    "MedNet",
    "create_mednet_pneumonia",
    "create_mednet_derma",
    "create_mednet_blood",
    "count_mednet_parameters",
    "get_model_size_mb",
    "print_model_summary",
]
