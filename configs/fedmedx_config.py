"""
FEDMED-X Master Configuration File
====================================
Central configuration hub for the entire FEDMED-X federated learning system.

This module defines all hyperparameters as Python dataclasses, organized into
seven logical sections. Each section is independently configurable and comes
with validation logic.

Sections:
    1. FederatedConfig  — FL orchestration parameters (FedProx, rounds, clients)
    2. ModelConfig      — MedNet architecture hyperparameters
    3. TrainingConfig   — Local training loop settings
    4. PrivacyConfig    — DP-SGD / Opacus privacy budget parameters
    5. CompressionConfig— TopK sparsification + INT8 quantization settings
    6. DataConfig       — Dataset selection, non-IID partitioning, cross-validation
    7. PathConfig       — Filesystem paths for checkpoints, logs, and outputs

Author:  Mohammad Zunayed
Course:  CSE 498A Capstone Project — BUBT
Version: 1.0.0
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ============================================================================
# CONSTANTS
# ============================================================================

# Number of output classes for each MedMNIST dataset.
# These values are fixed by the MedMNIST v2 specification and should not be changed.
NUM_CLASSES_MAP: Dict[str, int] = {
    "PneumoniaMNIST": 2,   # Binary: Normal vs Pneumonia
    "DermaMNIST":     7,   # 7 skin lesion categories
    "BloodMNIST":     8,   # 8 blood cell types
}

# Valid values for categorical configuration fields (used by validate_config)
_VALID_OPTIMIZERS = {"Adam", "AdamW", "SGD", "RMSprop"}
_VALID_SCHEDULERS = {"CosineAnnealing", "StepLR", "ReduceLROnPlateau", "OneCycleLR", "None"}


# ============================================================================
# DATACLASSES — One per logical section
# ============================================================================

@dataclass
class FederatedConfig:
    """
    Federated Learning orchestration parameters.

    Controls the Flower-based FL simulation: how many clients participate,
    how many communication rounds are run, and which aggregation strategy is used.

    Attributes:
        num_clients: Total simulated hospital clients (default: 5).
        num_rounds: Communication rounds between server and clients (default: 50).
        fraction_fit: Fraction of available clients selected per round.
                      1.0 means all clients participate every round.
        min_available_clients: Minimum clients required before a round can start.
        fedprox_mu: FedProx proximal term coefficient μ.
                    Higher μ = stronger penalty for local drift from global model.
                    μ = 0 recovers standard FedAvg.
        strategy_name: FL aggregation strategy identifier.
    """

    num_clients: int = 5
    num_rounds: int = 50
    fraction_fit: float = 1.0
    min_available_clients: int = 5
    fedprox_mu: float = 0.01
    strategy_name: str = "FedProx"


@dataclass
class ModelConfig:
    """
    MedNet model architecture hyperparameters.

    Defines the structure of the lightweight CNN backbone used for
    medical image classification on resource-constrained edge hardware.

    Attributes:
        model_name: Identifier for the model architecture.
        input_channels: Number of input image channels (3 for RGB MedMNIST).
        image_size: Input image spatial dimension in pixels (28×28 for MedMNIST v2).
        dropout_rate: Dropout probability for regularization (default: 0.4).
        num_classes: Dict mapping dataset name → number of output classes.
        use_cbam: Whether to include Convolutional Block Attention Module.
        use_separable_conv: Whether to use depthwise separable convolutions.
        activation: Activation function used throughout the network.
    """

    model_name: str = "MedNet"
    input_channels: int = 3
    image_size: int = 28
    dropout_rate: float = 0.4
    num_classes: Dict[str, int] = field(default_factory=lambda: NUM_CLASSES_MAP.copy())
    use_cbam: bool = True
    use_separable_conv: bool = True
    activation: str = "ReLU"


@dataclass
class TrainingConfig:
    """
    Local training loop hyperparameters.

    These settings control how each client trains its local copy of the
    model during a single federated round.

    Attributes:
        batch_size: Mini-batch size for local SGD.
        local_epochs: Number of epochs each client trains per FL round.
        learning_rate: Initial learning rate for the optimizer.
        weight_decay: L2 regularization coefficient.
        optimizer: Optimizer name (must be in _VALID_OPTIMIZERS).
        scheduler: Learning rate scheduler name.
        grad_clip_norm: Max L2 norm for gradient clipping (prevents exploding gradients).
        early_stopping_patience: Rounds without improvement before early stopping (0 = disabled).
        seed: Random seed for reproducibility.
    """

    batch_size: int = 32
    local_epochs: int = 5
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = "AdamW"
    scheduler: str = "CosineAnnealing"
    grad_clip_norm: float = 1.0
    early_stopping_patience: int = 10
    seed: int = 42


@dataclass
class PrivacyConfig:
    """
    Differential Privacy parameters for DP-SGD via Opacus.

    These settings control the formal (ε, δ)-DP guarantee provided
    for transmitted model updates.

    Attributes:
        use_dp: Master switch — when False, no DP noise is applied.
        target_epsilon: Target privacy budget ε (lower = stronger privacy).
        target_delta: Target δ parameter (should be < 1/N where N = dataset size).
        max_grad_norm: Per-sample gradient clipping threshold C.
        noise_multiplier: Gaussian noise standard deviation multiplier σ.
        delta: Alternative spelling of target_delta for compatibility.
    """

    use_dp: bool = True
    target_epsilon: float = 1.0
    target_delta: float = 1e-5
    max_grad_norm: float = 1.0
    noise_multiplier: float = 1.1

    @property
    def delta(self) -> float:
        """Alias for target_delta (used by some Opacus APIs)."""
        return self.target_delta


@dataclass
class CompressionConfig:
    """
    Communication efficiency parameters.

    Controls gradient sparsification and quantization applied before
    clients upload model updates to the aggregation server.

    Attributes:
        use_topk: Enable TopK gradient sparsification.
        topk_ratio: Fraction of gradients to keep (0.5 = keep top 50%).
        use_quantization: Enable INT8 quantization of model parameters.
        quantization_bits: Bit-width for quantization (8 for INT8).
    """

    use_topk: bool = True
    topk_ratio: float = 0.5
    use_quantization: bool = True
    quantization_bits: int = 8


@dataclass
class DataConfig:
    """
    Dataset and data partitioning parameters.

    Controls which MedMNIST datasets are used, how they are split
    into non-IID client partitions, and cross-validation settings.

    Attributes:
        datasets: List of MedMNIST dataset names to train/evaluate on.
        dirichlet_alpha: Dirichlet concentration parameter for non-IID split.
                         α → 0: extreme non-IID. α → ∞: IID.
        num_folds: Number of folds for stratified cross-validation.
        data_dir: Root directory where MedMNIST data is stored/downloaded.
        num_workers: DataLoader worker processes for parallel loading.
        val_split: Fraction of each client's data reserved for validation.
        test_split: Fraction reserved for held-out test evaluation.
    """

    datasets: List[str] = field(default_factory=lambda: [
        "PneumoniaMNIST",
        "DermaMNIST",
        "BloodMNIST",
    ])
    dirichlet_alpha: float = 0.1
    num_folds: int = 5
    data_dir: str = "./data"
    num_workers: int = 2
    val_split: float = 0.15
    test_split: float = 0.15


@dataclass
class PathConfig:
    """
    Filesystem path configuration.

    All paths use pathlib.Path for cross-platform compatibility.
    Directories are created automatically when accessed via ensure_dirs().

    Attributes:
        checkpoint_dir: Where model checkpoints (.pth files) are saved.
        log_dir: Where training logs (TensorBoard, CSV) are written.
        figures_dir: Where matplotlib figures and plots are exported.
        model_save_path: Full path to the best model checkpoint file.
        onnx_export_path: Where the ONNX-exported model is saved.
        tensorrt_engine_path: Where the TensorRT optimized engine is saved.
    """

    checkpoint_dir: str = "./results/checkpoints"
    log_dir: str = "./results/logs"
    figures_dir: str = "./results/figures"
    model_save_path: str = "./results/checkpoints/best_model.pth"
    onnx_export_path: str = "./results/checkpoints/model.onnx"
    tensorrt_engine_path: str = "./results/checkpoints/model.trt"

    def get_checkpoint_dir(self) -> Path:
        """Return checkpoint directory as a Path object."""
        return Path(self.checkpoint_dir)

    def get_log_dir(self) -> Path:
        """Return log directory as a Path object."""
        return Path(self.log_dir)

    def get_figures_dir(self) -> Path:
        """Return figures directory as a Path object."""
        return Path(self.figures_dir)

    def ensure_dirs(self) -> None:
        """
        Create all output directories if they don't already exist.

        Safe to call multiple times — uses exist_ok=True.
        """
        for dir_path in [self.checkpoint_dir, self.log_dir, self.figures_dir]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)


# ============================================================================
# MASTER CONFIG — Ties all sections together
# ============================================================================

@dataclass
class FEDMEDXConfig:
    """
    Master configuration aggregating all FEDMED-X settings.

    Instantiate this class to get a single object containing every
    hyperparameter needed to run the full pipeline.

    Usage:
        >>> cfg = FEDMEDXConfig()
        >>> print(f"Clients: {cfg.federated.num_clients}")
        >>> print(f"Differential Privacy enabled: {cfg.privacy.use_dp}")

    Each section can be overridden at construction time:
        >>> cfg = FEDMEDXConfig(
        ...     federated=FederatedConfig(num_rounds=100),
        ...     privacy=PrivacyConfig(use_dp=False),
        ... )
    """

    federated: FederatedConfig = field(default_factory=FederatedConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    data: DataConfig = field(default_factory=DataConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    def __post_init__(self) -> None:
        """Ensure output directories exist on instantiation."""
        self.paths.ensure_dirs()

    def to_dict(self) -> Dict[str, Dict]:
        """
        Flatten the config into a nested dictionary for serialization.

        Returns:
            Dict with section names as top-level keys, each mapping to
            the dataclass fields as a dict.
        """
        import dataclasses as dc
        return {
            "federated": dc.asdict(self.federated),
            "model": dc.asdict(self.model),
            "training": dc.asdict(self.training),
            "privacy": dc.asdict(self.privacy),
            "compression": dc.asdict(self.compression),
            "data": dc.asdict(self.data),
            "paths": dc.asdict(self.paths),
        }


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_num_classes(dataset_name: str) -> int:
    """
    Return the number of output classes for a given MedMNIST dataset.

    Args:
        dataset_name: One of 'PneumoniaMNIST', 'DermaMNIST', 'BloodMNIST'.

    Returns:
        Number of classes (int).

    Raises:
        KeyError: If the dataset_name is not in NUM_CLASSES_MAP.

    Example:
        >>> get_num_classes("BloodMNIST")
        8
    """
    if dataset_name not in NUM_CLASSES_MAP:
        raise KeyError(
            f"Unknown dataset '{dataset_name}'. "
            f"Valid datasets: {list(NUM_CLASSES_MAP.keys())}"
        )
    return NUM_CLASSES_MAP[dataset_name]


def validate_config(cfg: Optional[FEDMEDXConfig] = None) -> List[str]:
    """
    Validate all configuration sections and return a list of error messages.

    An empty list means the configuration is valid.

    Args:
        cfg: A FEDMEDXConfig instance. If None, a default config is created.

    Returns:
        List of human-readable error strings. Empty list = all good.
    """
    if cfg is None:
        cfg = FEDMEDXConfig()

    errors: List[str] = []

    # --- FederatedConfig checks ---
    if cfg.federated.num_clients < 2:
        errors.append("federated.num_clients must be at least 2.")
    if cfg.federated.num_rounds < 1:
        errors.append("federated.num_rounds must be at least 1.")
    if not (0.0 < cfg.federated.fraction_fit <= 1.0):
        errors.append("federated.fraction_fit must be in (0.0, 1.0].")
    if cfg.federated.min_available_clients > cfg.federated.num_clients:
        errors.append(
            "federated.min_available_clients cannot exceed num_clients."
        )
    if cfg.federated.fedprox_mu < 0.0:
        errors.append("federated.fedprox_mu must be >= 0.0.")

    # --- ModelConfig checks ---
    if cfg.model.input_channels not in (1, 3):
        errors.append("model.input_channels must be 1 (grayscale) or 3 (RGB).")
    if cfg.model.image_size < 8:
        errors.append("model.image_size must be at least 8.")
    if not (0.0 <= cfg.model.dropout_rate < 1.0):
        errors.append("model.dropout_rate must be in [0.0, 1.0).")
    for ds_name in cfg.model.num_classes:
        if ds_name not in NUM_CLASSES_MAP:
            errors.append(
                f"model.num_classes key '{ds_name}' is not a known dataset. "
                f"Known: {list(NUM_CLASSES_MAP.keys())}"
            )

    # --- TrainingConfig checks ---
    if cfg.training.batch_size < 1:
        errors.append("training.batch_size must be >= 1.")
    if cfg.training.local_epochs < 1:
        errors.append("training.local_epochs must be >= 1.")
    if cfg.training.learning_rate <= 0.0:
        errors.append("training.learning_rate must be > 0.0.")
    if cfg.training.weight_decay < 0.0:
        errors.append("training.weight_decay must be >= 0.0.")
    if cfg.training.optimizer not in _VALID_OPTIMIZERS:
        errors.append(
            f"training.optimizer '{cfg.training.optimizer}' not recognized. "
            f"Valid: {sorted(_VALID_OPTIMIZERS)}"
        )
    if cfg.training.scheduler not in _VALID_SCHEDULERS:
        errors.append(
            f"training.scheduler '{cfg.training.scheduler}' not recognized. "
            f"Valid: {sorted(_VALID_SCHEDULERS)}"
        )

    # --- PrivacyConfig checks ---
    if cfg.privacy.target_epsilon <= 0.0:
        errors.append("privacy.target_epsilon must be > 0.0.")
    if cfg.privacy.target_delta <= 0.0 or cfg.privacy.target_delta >= 1.0:
        errors.append("privacy.target_delta must be in (0.0, 1.0).")
    if cfg.privacy.max_grad_norm <= 0.0:
        errors.append("privacy.max_grad_norm must be > 0.0.")
    if cfg.privacy.noise_multiplier <= 0.0:
        errors.append("privacy.noise_multiplier must be > 0.0.")

    # --- CompressionConfig checks ---
    if not (0.0 < cfg.compression.topk_ratio <= 1.0):
        errors.append("compression.topk_ratio must be in (0.0, 1.0].")
    if cfg.compression.quantization_bits not in (2, 4, 8, 16, 32):
        errors.append("compression.quantization_bits should be one of 2, 4, 8, 16, 32.")

    # --- DataConfig checks ---
    if len(cfg.data.datasets) == 0:
        errors.append("data.datasets must contain at least one dataset name.")
    for ds in cfg.data.datasets:
        if ds not in NUM_CLASSES_MAP:
            errors.append(
                f"data.datasets contains unknown dataset '{ds}'. "
                f"Known: {list(NUM_CLASSES_MAP.keys())}"
            )
    if cfg.data.dirichlet_alpha <= 0.0:
        errors.append("data.dirichlet_alpha must be > 0.0.")
    if cfg.data.num_folds < 2:
        errors.append("data.num_folds must be at least 2 for cross-validation.")
    if cfg.data.num_workers < 0:
        errors.append("data.num_workers must be >= 0.")
    if not (0.0 <= cfg.data.val_split < 1.0):
        errors.append("data.val_split must be in [0.0, 1.0).")
    if not (0.0 <= cfg.data.test_split < 1.0):
        errors.append("data.test_split must be in [0.0, 1.0).")
    if cfg.data.val_split + cfg.data.test_split >= 1.0:
        errors.append("data.val_split + data.test_split must be < 1.0.")

    # --- PathConfig: warn (not error) if dirs don't exist ---
    for label, path_str in [
        ("checkpoint_dir", cfg.paths.checkpoint_dir),
        ("log_dir", cfg.paths.log_dir),
        ("figures_dir", cfg.paths.figures_dir),
    ]:
        p = Path(path_str)
        if not p.exists():
            # This is a warning-level issue (dirs may not be created yet),
            # but we surface it so the user knows they'll be auto-created.
            pass  # Directories are created by ensure_dirs(); not an error.

    return errors


def print_config(cfg: Optional[FEDMEDXConfig] = None) -> None:
    """
    Pretty-print all configuration sections to stdout.

    Useful for confirming settings before launching a long training run.

    Args:
        cfg: A FEDMEDXConfig instance. If None, prints the default config.
    """
    if cfg is None:
        cfg = FEDMEDXConfig()

    # Ensure we can print Unicode characters on Windows terminals
    separator = "=" * 62

    print(f"\n{separator}")
    print("  FEDMED-X  —  Configuration Summary")
    print(f"{separator}\n")

    sections: List[Tuple[str, object]] = [
        ("1. FEDERATED LEARNING",   cfg.federated),
        ("2. MODEL ARCHITECTURE",   cfg.model),
        ("3. LOCAL TRAINING",       cfg.training),
        ("4. DIFFERENTIAL PRIVACY", cfg.privacy),
        ("5. COMPRESSION",          cfg.compression),
        ("6. DATA & PARTITIONING",  cfg.data),
        ("7. FILESYSTEM PATHS",     cfg.paths),
    ]

    for title, section in sections:
        print(f"  [{title}]")
        print(f"  {'-' * 56}")
        # Use dataclass fields to iterate
        import dataclasses as dc
        for field_info in dc.fields(section):
            value = getattr(section, field_info.name)
            # Format value nicely
            if isinstance(value, float):
                formatted = f"{value:.6g}"
            elif isinstance(value, list):
                formatted = str(value)
            elif isinstance(value, dict):
                formatted = str(value)
            else:
                formatted = str(value)
            print(f"    {field_info.name:<28s} = {formatted}")
        print()

    print(f"{separator}")

    # Validate and report
    errors = validate_config(cfg)
    if errors:
        print("  [!] CONFIGURATION ERRORS:")
        for err in errors:
            print(f"      - {err}")
    else:
        print("  [OK] Configuration is valid.")
    print(f"{separator}\n")


# ============================================================================
# SELF-TEST — Runs when this file is executed directly
# ============================================================================

if __name__ == "__main__":
    """
    Simple self-test to verify the configuration module works correctly.

    Covers:
        1. Default config creation
        2. All utility functions
        3. Validation logic
        4. Custom config override
        5. Edge cases (invalid inputs)
    """
    print("Running FEDMED-X configuration self-test...\n")

    # --- Test 1: Default config ---
    print("Test 1: Creating default FEDMEDXConfig...")
    cfg = FEDMEDXConfig()
    assert cfg.federated.num_clients == 5
    assert cfg.model.model_name == "MedNet"
    assert cfg.privacy.use_dp is True
    assert cfg.compression.topk_ratio == 0.5
    print("  PASSED\n")

    # --- Test 2: get_num_classes ---
    print("Test 2: get_num_classes()...")
    assert get_num_classes("PneumoniaMNIST") == 2
    assert get_num_classes("DermaMNIST") == 7
    assert get_num_classes("BloodMNIST") == 8
    try:
        get_num_classes("UnknownDataset")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass  # Expected
    print("  PASSED\n")

    # --- Test 3: validate_config with defaults ---
    print("Test 3: validate_config() on default config...")
    errors = validate_config(cfg)
    assert len(errors) == 0, f"Unexpected errors: {errors}"
    print("  PASSED (no errors)\n")

    # --- Test 4: validate_config with invalid values ---
    print("Test 4: validate_config() with invalid values...")
    bad_cfg = FEDMEDXConfig(
        federated=FederatedConfig(num_clients=1, fraction_fit=0.0),
        training=TrainingConfig(learning_rate=-0.1, optimizer="NonsenseOptimizer"),
    )
    bad_errors = validate_config(bad_cfg)
    assert len(bad_errors) > 0, "Expected errors for invalid config"
    print(f"  PASSED (found {len(bad_errors)} errors, as expected)\n")

    # --- Test 5: PathConfig ensure_dirs ---
    print("Test 5: PathConfig.ensure_dirs()...")
    cfg.paths.ensure_dirs()
    assert Path(cfg.paths.checkpoint_dir).exists()
    assert Path(cfg.paths.log_dir).exists()
    assert Path(cfg.paths.figures_dir).exists()
    print("  PASSED (directories created)\n")

    # --- Test 6: to_dict serialization ---
    print("Test 6: to_dict() serialization...")
    d = cfg.to_dict()
    assert isinstance(d, dict)
    assert "federated" in d
    assert d["federated"]["num_clients"] == 5
    print("  PASSED\n")

    # --- Test 7: print_config ---
    print("Test 7: print_config()...")
    print_config(cfg)
    print("  PASSED (visual inspection above)\n")

    # --- Test 8: Custom config override at construction ---
    print("Test 8: Custom config override...")
    custom_cfg = FEDMEDXConfig(
        federated=FederatedConfig(num_rounds=100, fedprox_mu=0.05),
        privacy=PrivacyConfig(use_dp=False),
    )
    assert custom_cfg.federated.num_rounds == 100
    assert custom_cfg.federated.fedprox_mu == 0.05
    assert custom_cfg.privacy.use_dp is False
    # Other sections should retain defaults
    assert custom_cfg.model.dropout_rate == 0.4
    print("  PASSED\n")

    # --- Test 9: PrivacyConfig.delta property ---
    print("Test 9: PrivacyConfig.delta alias...")
    pc = PrivacyConfig(target_delta=2e-5)
    assert pc.delta == 2e-5
    print("  PASSED\n")

    print("=" * 62)
    print("  ALL TESTS PASSED — Configuration module is working correctly.")
    print("=" * 62)
