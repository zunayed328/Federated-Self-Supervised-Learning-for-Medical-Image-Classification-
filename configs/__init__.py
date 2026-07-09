"""
FEDMED-X Configuration Package

This package contains all configuration dataclasses and utility functions
for the FEDMED-X Federated Learning system.

Modules:
    fedmedx_config: Central configuration hub with all hyperparameters
    model_config: (Future) Model-specific architectural configurations
"""

from configs.fedmedx_config import (
    FederatedConfig,
    ModelConfig,
    TrainingConfig,
    PrivacyConfig,
    CompressionConfig,
    DataConfig,
    PathConfig,
    FEDMEDXConfig,
    get_num_classes,
    validate_config,
    print_config,
    NUM_CLASSES_MAP,
)

__all__ = [
    "FederatedConfig",
    "ModelConfig",
    "TrainingConfig",
    "PrivacyConfig",
    "CompressionConfig",
    "DataConfig",
    "PathConfig",
    "FEDMEDXConfig",
    "get_num_classes",
    "validate_config",
    "print_config",
    "NUM_CLASSES_MAP",
]
