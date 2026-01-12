import os
from typing import Optional

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from datasets import load_dataset


class Flickr8kDataset(Dataset):
    """
    Flickr8k Dataset loader for SAT-DCGAN.

    By default, this loader uses the Hugging Face `datasets` library.
    A local fallback is supported if images and captions are available
    under data/flickr8k/.
    """

    def __init__(
        self,
        split: str = "train",
        image_size: int = 64,
        use_hf: bool = True,
        data_root: Optional[str] = None,
    ):
        """
        Args:
            split (str): Dataset split ('train', 'test', or 'validation')
            image_size (int): Image resolution (default: 64)
            use_hf (bool): Use Hugging Face datasets if True
            data_root (str): Local dataset path (optional)
        """
        self.split = split
        self.image_size = image_size
        self.use_hf = use_hf
        self.data_root = data_root

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            ),
        ])

        if self.use_hf:
            self.dataset = load_dataset(
                "jxie/flickr8k",
                split=self._map_split(split)
            )
        else:
            if data_root is None:
                raise ValueError("data_root must be specified for local dataset usage.")
            self._load_local_dataset()

    def _map_split(self, split: str) -> str:
        """Map generic split names to Hugging Face splits."""
        if split == "train":
            return "train"
        elif split in ["val", "validation"]:
            return "validation"
        elif split == "test":
            return "test"
        else:
            raise ValueError(f"Unknown split: {split}")

    def _load_local_dataset(self):
        """
        Local dataset loader (fallback).
        Expected structure:
        data/flickr8k/
            ├── images/
            └── captions.txt
        """
        captions_file = os.path.join(self.data_root, "captions.txt")
        images_dir = os.path.join(self.data_root, "images")

        if not os.path.exists(captions_file):
            raise FileNotFoundError(f"Captions file not found: {captions_file}")

        self.samples = []
        with open(captions_file, "r", encoding="utf-8") as f:
            for line in f:
                image_name, caption = line.strip().split("\t")
                image_path = os.path.join(images_dir, image_name)
                if os.path.exists(image_path):
                    self.samples.append((image_path, caption))

    def __len__(self):
        if self.use_hf:
            return len(self.dataset)
        return len(self.samples)

    def __getitem__(self, idx):
        if self.use_hf:
            sample = self.dataset[idx]
            image = sample["image"]
            caption = sample["caption"]
        else:
            image_path, caption = self.samples[idx]
            image = Image.open(image_path).convert("RGB")

        image = self.transform(image)
        return image, caption
