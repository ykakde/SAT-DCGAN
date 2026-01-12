# SAT-DCGAN

This repository provides a **reference implementation** of the **Self-Attention Transformer-based DCGAN (SAT-DCGAN)** model proposed in the accompanying research paper.

The implementation is intended to support **reproducibility and transparency** by exposing the full model architecture, training procedure, and evaluation pipeline described in the paper.

---

## Overview

SAT-DCGAN integrates:
- A **DCGAN-style generator and discriminator**
- **Self-Attention** modules for modeling long-range spatial dependencies
- A **Transformer-based (T5) text encoder** used as a frozen feature extractor
- **Wasserstein GAN** training with spectral normalization for stability

The system is designed for **text-to-image generation** and follows the training procedure described in the paper (Algorithm 1).

---

## Repository Structure

```
SAT-DCGAN/
├── configs/        # Experiment and training configuration files
├── data/           # Dataset loaders and dataset-specific documentation
├── models/         # Generator, Discriminator, Self-Attention, Text Encoder
├── training/       # Training loop and loss definitions
├── scripts/        # Training, evaluation, and plotting scripts
├── metrics/        # Evaluation metric implementations
├── requirements.txt
└── README.md
```

Dataset-specific details and licensing information are provided in `data/README.md`.

---

## Training

To start training:

```bash
python scripts/train_sat_dcgan.py
```

The training script:
- Loads configuration from `configs/sat_dcgan.yaml`
- Trains the model using the Wasserstein GAN objective
- Periodically saves generated samples and model checkpoints

---

## Evaluation

After training, evaluation metrics can be computed using:

```bash
python scripts/evaluate.py
```

The evaluation pipeline supports metrics such as:
- FID
- Inception Score
- R-Precision
- CLIPScore

Metric computation may require a subset or full dataset depending on available compute resources.

---

## Notes on Reproducibility

This repository serves as a **reference implementation** aligned with the proposed architecture and training procedure.  
Due to the stochastic nature of GAN training and differences in hardware and runtime environments, exact numerical results may vary, while qualitative behavior and relative trends remain consistent.

---

## Code Availability

The source code accompanying the paper is provided through this repository to support reproducibility and further research. Dataset usage follows the original dataset licenses.

---

## Requirements

Core dependencies are listed in `requirements.txt`.  
The implementation is based on **PyTorch** and uses **Hugging Face Transformers** for text encoding.

---

Hardware Setup
All experiments were conducted on a single GPU workstation. The specific hardware configuration is reported for reference only and does not constitute a requirement for reproducing the proposed method.

---