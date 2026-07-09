"""
MedMNIST v2 DataLoader — FEDMED-X
===================================
Production-grade data loading pipeline for MedMNIST v2 medical image
classification datasets, designed for the FEDMED-X federated learning
system deployed on NVIDIA Jetson Nano.

Datasets supported:
    PneumoniaMNIST  —   2 classes,   5,856 images  (binary)
    DermaMNIST      —   7 classes,  10,015 images  (skin lesions)
    BloodMNIST      —   8 classes,  17,092 images  (blood cells)

All images: 28 × 28 RGB, normalized to [-1, 1].

Key features:
    - MedMNIST v2 official API integration
    - Medical-grade transforms (minimal augmentation to preserve
      diagnostic features)
    - Class imbalance analysis with Focal Loss weight computation
    - Batch visualization for data quality inspection
    - Cross-dataset statistical comparison
    - Dataset integrity verification

Reference:
    Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H.,
    & Ni, B. (2023). "MedMNIST v2: A Large-Scale Lightweight Benchmark
    for 2D and 3D Biomedical Image Classification." Scientific Data.
    https://medmnist.com/

Colab compatibility:
    - Self-contained — no file imports from src.*
    - Assumes medmnist, torch, torchvision already installed
    - No __file__ or sys.path manipulation

Author:  Mohammad Zunayed
Course:  CSE 498A Capstone Project — BUBT
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import numpy as np
from typing import Dict, Tuple, List, Optional, Union, Any
from collections import Counter
import math
import time
import os

# ============================================================================
# NOTE FOR GOOGLE COLAB USERS
# ============================================================================
# The medmnist package must be installed before running this cell:
#     !pip install medmnist
#
# For local development, uncomment the line below:
#     import medmnist
#
# In Colab, the package is installed via pip in an earlier cell.
# ============================================================================


# ============================================================================
# CONSTANTS — Dataset metadata
# ============================================================================

# Number of classes per dataset (fixed by MedMNIST v2 specification)
NUM_CLASSES_MAP: Dict[str, int] = {
    "PneumoniaMNIST": 2,
    "DermaMNIST": 7,
    "BloodMNIST": 8,
}

# Expected dataset sizes (train / val / test) for integrity verification
# Source: MedMNIST v2 paper (Yang et al., 2023), Table 1
EXPECTED_SIZES: Dict[str, Dict[str, int]] = {
    "PneumoniaMNIST": {"train": 4708, "val": 524, "test": 624},
    "DermaMNIST":     {"train": 7007, "val": 1003, "test": 2005},
    "BloodMNIST":     {"train": 11959, "val": 1712, "test": 3421},
}

# Class labels for each dataset (human-readable names)
CLASS_NAMES: Dict[str, Dict[int, str]] = {
    "PneumoniaMNIST": {
        0: "Normal",
        1: "Pneumonia",
    },
    "DermaMNIST": {
        0: "Actinic Keratoses / IEC (AKIEC)",
        1: "Basal Cell Carcinoma (BCC)",
        2: "Benign Keratosis (BKL)",
        3: "Dermatofibroma (DF)",
        4: "Melanoma (MEL)",
        5: "Melanocytic Nevi (NV)",
        6: "Vascular Lesions (VASC)",
    },
    "BloodMNIST": {
        0: "Basophil",
        1: "Eosinophil",
        2: "Erythroblast",
        3: "Immature Granulocyte (IG)",
        4: "Lymphocyte",
        5: "Monocyte",
        6: "Neutrophil",
        7: "Platelet",
    },
}

# Normalization constants: maps pixel values from [0, 1] → [-1, 1]
MEDMNIST_MEAN = (0.5, 0.5, 0.5)
MEDMNIST_STD  = (0.5, 0.5, 0.5)

# Valid dataset names for input validation
_VALID_DATASETS = frozenset(NUM_CLASSES_MAP.keys())


# ============================================================================
# MEDICAL TRANSFORMS
# ============================================================================

class MedicalTransforms:
    """
    Standardized image transforms for MedMNIST medical images.

    Medical images are sensitive to aggressive augmentation — diagnostic
    features can be destroyed by random crops, flips, or color jitter.
    This class provides conservative transforms suitable for medical
    image classification.

    Transform pipeline:
        1. ToTensor()      — PIL Image [0, 255] → FloatTensor [0.0, 1.0]
        2. Normalize()     — [0.0, 1.0] → [-1.0, 1.0] using MEDMNIST_MEAN/STD

    Training transforms:  ToTensor + Normalize (no augmentation)
    Validation transforms: Identical to training (deterministic)
    Test transforms:       Identical to training (deterministic)

    The [-1, 1] normalization range is chosen because:
        - It is zero-centered, which improves convergence for models
          with BatchNorm layers
        - It matches common pretrained model input ranges (though we
          train from scratch for MedMNIST)
        - Standard for MedMNIST benchmarks

    Attributes:
        train_transform: Compose transform chain for training data.
        val_transform:   Compose transform chain for validation data.
        test_transform:  Compose transform chain for test data.
    """

    def __init__(self) -> None:
        # ToTensor: PIL [0, 255] uint8 → FloatTensor [0.0, 1.0]
        # Normalize: (x - mean) / std → [0,1] maps to [-1, 1]
        self.train_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=MEDMNIST_MEAN, std=MEDMNIST_STD),
        ])

        # Validation and test use identical transforms — no augmentation
        self.val_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=MEDMNIST_MEAN, std=MEDMNIST_STD),
        ])

        self.test_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=MEDMNIST_MEAN, std=MEDMNIST_STD),
        ])

    def get_train_transform(self) -> T.Compose:
        """Return the training transform pipeline."""
        return self.train_transform

    def get_val_transform(self) -> T.Compose:
        """Return the validation transform pipeline."""
        return self.val_transform

    def get_test_transform(self) -> T.Compose:
        """Return the test transform pipeline."""
        return self.test_transform

    def __repr__(self) -> str:
        return (
            f"MedicalTransforms("
            f"mean={MEDMNIST_MEAN}, "
            f"std={MEDMNIST_STD})"
        )


# ============================================================================
# MEDMNIST DATASET LOADER — Core data pipeline class
# ============================================================================

class MedMNISTDataLoader:
    """
    Unified data loader for all MedMNIST v2 medical image datasets.

    Handles downloading, splitting, transforming, and batching of
    MedMNIST medical image data for the FEDMED-X federated learning
    pipeline.

    Architecture:
        For each dataset name, this class maps to the corresponding
        medmnist dataset class, creates train/val/test splits, wraps
        them with MedicalTransforms, and returns standard PyTorch
        DataLoader objects.

    Usage:
        >>> loader = MedMNISTDataLoader("PneumoniaMNIST", batch_size=32)
        >>> loader.download_dataset()
        >>> train_loader = loader.get_train_loader()
        >>> for images, labels in train_loader:
        ...     print(images.shape)  # (32, 3, 28, 28)

    Args:
        dataset_name: One of "PneumoniaMNIST", "DermaMNIST", "BloodMNIST".
        batch_size:   Mini-batch size for DataLoaders (default: 32).
        num_workers:  Number of subprocesses for data loading (default: 2).
                      Use 0 if experiencing multiprocessing issues in Colab.
        data_dir:     Root directory for dataset storage (default: './data').

    Raises:
        ValueError: If dataset_name is not a recognized MedMNIST dataset.
        ImportError: If medmnist package is not installed.
    """

    # Mapping from dataset name string to medmnist class
    # Lazily resolved on first use to avoid import errors when
    # medmnist is not installed
    _DATASET_CLASSES: Optional[Dict[str, type]] = None

    def __init__(
        self,
        dataset_name: str,
        batch_size: int = 32,
        num_workers: int = 2,
        data_dir: str = "./data",
    ) -> None:
        # --- Input validation ---
        if dataset_name not in _VALID_DATASETS:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Valid datasets: {sorted(_VALID_DATASETS)}"
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {num_workers}")

        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.num_workers = max(0, num_workers)  # Colab sometimes needs 0
        self.data_dir = data_dir

        # Number of classes for this dataset
        self.num_classes = NUM_CLASSES_MAP[dataset_name]

        # Device-aware DataLoader settings
        self._pin_memory = torch.cuda.is_available()

        # Transforms pipeline
        self.transforms = MedicalTransforms()

        # Underlying datasets (populated by download_dataset())
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

        # Lazy-init the dataset class mapping
        self._resolve_dataset_classes()

    def _resolve_dataset_classes(self) -> None:
        """
        Lazily resolve dataset name → medmnist class mapping.

        This is called once on first instantiation. We use lazy loading
        so the class can be imported even when medmnist is not installed
        (helpful for syntax checking in local IDE).
        """
        if MedMNISTDataLoader._DATASET_CLASSES is not None:
            return

        try:
            import medmnist
            MedMNISTDataLoader._DATASET_CLASSES = {
                "PneumoniaMNIST": medmnist.PneumoniaMNIST,
                "DermaMNIST":     medmnist.DermaMNIST,
                "BloodMNIST":     medmnist.BloodMNIST,
            }
        except ImportError as e:
            raise ImportError(
                "medmnist package is required. Install it with:\n"
                "    pip install medmnist\n\n"
                f"Original error: {e}"
            )
        except AttributeError as e:
            raise ImportError(
                f"medmnist package found but missing expected dataset class. "
                f"Update with: pip install --upgrade medmnist\n"
                f"Original error: {e}"
            )

    def _get_dataset_class(self) -> type:
        """Return the medmnist dataset class for the current dataset_name."""
        assert MedMNISTDataLoader._DATASET_CLASSES is not None
        return MedMNISTDataLoader._DATASET_CLASSES[self.dataset_name]

    # ------------------------------------------------------------------
    # Download & Prepare
    # ------------------------------------------------------------------

    def download_dataset(self, verbose: bool = True) -> None:
        """
        Download (if needed) and prepare train/val/test splits.

        MedMNIST datasets are small (~10-30 MB each), so downloads are
        fast.  The 'download=True' flag only triggers a network request
        on the first call — subsequent calls use the cached local copy.

        Args:
            verbose: If True, print download progress and dataset info.
        """
        DatasetClass = self._get_dataset_class()

        if verbose:
            print(f"Loading {self.dataset_name}...")

        # --- Create dataset splits ---
        # Each split is downloaded independently.  MedMNIST handles
        # the npz file caching automatically.
        os.makedirs(self.data_dir, exist_ok=True)

        self.train_dataset = DatasetClass(
            split="train",
            transform=self.transforms.get_train_transform(),
            download=True,
            root=self.data_dir,
            size=28,          # 28×28 resolution
            as_rgb=True,      # Always 3-channel RGB
        )

        self.val_dataset = DatasetClass(
            split="val",
            transform=self.transforms.get_val_transform(),
            download=True,
            root=self.data_dir,
            size=28,
            as_rgb=True,
        )

        self.test_dataset = DatasetClass(
            split="test",
            transform=self.transforms.get_test_transform(),
            download=True,
            root=self.data_dir,
            size=28,
            as_rgb=True,
        )

        if verbose:
            info = self.get_dataset_info()
            print(
                f"  Train: {info['train_size']:,} images | "
                f"Val: {info['val_size']:,} | "
                f"Test: {info['test_size']:,} | "
                f"Classes: {info['num_classes']}"
            )

    # ------------------------------------------------------------------
    # DataLoader factory methods
    # ------------------------------------------------------------------

    def get_train_loader(self) -> DataLoader:
        """
        Return a DataLoader for the training split.

        The loader shuffles data for stochastic gradient descent and
        uses pin_memory if a GPU is available for faster host→device
        transfers.

        Returns:
            DataLoader yielding (images, labels) batches.
            images: (B, 3, 28, 28) float32 tensor, range [-1, 1]
            labels: (B,) int64 tensor, range [0, num_classes-1]

        Raises:
            RuntimeError: If download_dataset() has not been called.
        """
        if self.train_dataset is None:
            raise RuntimeError(
                "Dataset not loaded. Call download_dataset() first."
            )
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,                      # Random order for training
            num_workers=self.num_workers,
            pin_memory=self._pin_memory,
            drop_last=False,                   # Keep the last incomplete batch
        )

    def get_val_loader(self) -> DataLoader:
        """
        Return a DataLoader for the validation split.

        No shuffling — validation order is deterministic for
