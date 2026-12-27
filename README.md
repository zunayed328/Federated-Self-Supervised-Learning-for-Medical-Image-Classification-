# FEDMED-X

Building blocks for federated medical image classification: a small attention-based CNN, losses for imbalanced data, and a data pipeline for three MedMNIST datasets. The goal is for hospitals to train a shared model without sending patient images anywhere.

This is my CSE 498A capstone project at BUBT.

## Status

| Part | State |
|:--|:--|
| MedNet model with CBAM attention | In this repository |
| Focal loss for imbalanced classes | In this repository |
| MedMNIST data pipeline | In this repository |
| Configuration for federated training, privacy and compression | In this repository |
| Federated training loop (Flower, FedProx) | Planned, not in this repository yet |
| Differential privacy (Opacus) and update compression | Planned, not in this repository yet |
| Jetson Nano deployment | Planned |

There are no trained models or results here yet.

## How it is meant to work

1. Each simulated hospital trains MedNet on its own images.
2. Only model updates are sent to the server.
3. The server combines the updates into a new global model.
4. Every hospital receives the new model and the next round starts.

The default configuration describes this setup:

| Setting | Default |
|:--|:--|
| Clients and rounds | 5 clients, 50 rounds, 5 local epochs |
| Strategy | FedProx, mu = 0.01 |
| Data split | Non-IID, Dirichlet alpha = 0.1 |
| Privacy | DP-SGD target, epsilon = 1.0, delta = 1e-5 |
| Compression | Top 50% of gradients, INT8 quantization |

## Model and data

**MedNet** has five residual stages (64 to 1024 channels) built from depthwise separable convolutions, with channel and spatial attention (CBAM) in each stage. It has about 3.5 million parameters.

| Dataset | Classes | Images |
|:--|--:|--:|
| PneumoniaMNIST | 2 | 5,856 |
| DermaMNIST | 7 | 10,015 |
| BloodMNIST | 8 | 17,092 |

All images are 28 × 28 pixels.

## Try it

You need Python 3 with PyTorch.

```bash
git clone https://github.com/zunayed328/Federated-Self-Supervised-Learning-for-Medical-Image-Classification-.git fedmedx
cd fedmedx
pip install torch torchvision medmnist numpy
```

`src/models/mednet.py` was written for Google Colab, so its CBAM import is commented out. To run it locally, uncomment this line near the top of the file:

```python
from src.models.cbam import CBAM
```

Then, from the repository root:

```python
import torch
from src.models import create_mednet_blood, get_focal_loss

model = create_mednet_blood()                 # 8 blood cell classes
logits = model(torch.randn(4, 3, 28, 28))     # shape: (4, 8)
loss = get_focal_loss(num_classes=8)(logits, torch.tensor([0, 3, 5, 7]))
```

## Files

| Path | Contents |
|:--|:--|
| `configs/fedmedx_config.py` | All settings, as Python dataclasses |
| `src/models/mednet.py` | MedNet backbone |
| `src/models/cbam.py` | Channel and spatial attention |
| `src/models/focal_loss.py` | Binary and multi-class focal loss |
| `src/data/dataloader.py` | Download, transforms, loaders and class balance checks |
| `main.txt` | LaTeX source of the project proposal |

## References

- Woo et al., [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521), ECCV 2018
- Lin et al., [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002), ICCV 2017
- Yang et al., [MedMNIST v2](https://medmnist.com/), Scientific Data, 2023

## Author

Mohammad Zunayed, [GitHub](https://github.com/zunayed328), [LinkedIn](https://www.linkedin.com/in/mohammad-zunayed-7793122a3/)
