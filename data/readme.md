SAT-DCGAN: Text-to-Image Generation

This repository provides a reference PyTorch implementation of SAT-DCGAN, a Self-Attention and Transformer-enhanced DCGAN for text-to-image synthesis.
The code is designed to be faithful to the architecture and training procedure described in the paper, while remaining lightweight and reproducible.

Repository Structure:
SAT-DCGAN/

├── data/            # Dataset loaders and access instructions

├── models/          # Generator, discriminator, attention, text encoder

├── training/        # Training loop and losses

├── metrics/         # Evaluation metrics

├── scripts/         # Training and evaluation scripts

├── configs/         # YAML configuration files

└── checkpoints/     # Saved model checkpoints

Dataset Usage and Access

This directory contains dataset access logic and optional local storage for the SAT-DCGAN project.
Due to dataset licensing restrictions, raw images and annotations are not included in this repository.

Supported Datasets

CUB-200-2011 (fine-grained bird images with captions)

Flickr8k (natural images with textual descriptions)

These datasets are widely used benchmarks for text-to-image synthesis.

Default Access: Hugging Face Datasets (Recommended)

By default, datasets are loaded using the Hugging Face datasets library.

Advantages:

No manual download required

Works seamlessly on local machines and Google Colab

Automatic caching after first use

Consistent dataset versions

from datasets import load_dataset
dataset = load_dataset("flickr8k")

If Hugging Face access is unavailable, datasets may be downloaded manually and placed under this directory using the following structure:

data/
├── cub/
│   ├── images/
│   ├── captions/
│   └── splits.txt
│
└── flickr8k/
    ├── images/
    ├── captions.txt
    └── splits.txt

Official Dataset Sources

CUB-200-2011
https://www.vision.caltech.edu/datasets/cub_200_2011/

Flickr8k
https://www.kaggle.com/datasets/adityajn105/flickr8k

(or the original UIUC release)

Users are responsible for complying with the respective dataset licenses.

Important Notes

Images are resized to 64×64 during preprocessing, as described in the paper.

Only dataset loaders and preprocessing code are provided here.

No dataset content is redistributed in this repository.

Sanity Check

After setup, users are encouraged to run a small batch loading test using the provided training or evaluation scripts to verify dataset access.

This dataset structure is designed to ensure reproducibility, portability, and compliance with journal requirements.


