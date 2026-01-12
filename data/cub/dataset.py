import os
import random
from typing import Optional

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from datasets import load_dataset


class CUB200Dataset(Dataset):
    """
    CUB-200-2011 Dataset loader for SAT-DCGAN.

    - Uses Hugging Face dataset: cassiekang/cub200_dataset
    - Returns exactly ONE caption per image
    - Supports local fallback (optional)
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
            split (str): 'train' or 'test'
            image_size (int): Output image resolution (default: 64)
            use_hf (bool): Use Hugging Face dataset if True
            data_root (str): Local dataset root (only if use_hf=False)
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
                std=[0.5, 0.5, 0.5],
            ),
        ])

        if self.use_hf:
            # IMPORTANT: Explicit HF dataset ID (locked)
            self.dataset = load_dataset(
                "cassiekang/cub200_dataset",
                split=self._map_split(split)
            )
        else:
            if data_root is None:
                raise ValueError("data_root must be provided when use_hf=False")
            self._load_local_dataset()

    def _map_split(self, split: str) -> str:
        if split == "train":
            return "train"
        elif split == "test":
            return "test"
        else:
            raise ValueError(f"Unknown split: {split}")

    def _load_local_dataset(self):
        """
        Local fallback loader.
        Expected structure:
        data/cub/
            ├── images/
            ├── captions/
            └── splits.txt
        """
        images_dir = os.path.join(self.data_root, "images")
        captions_dir = os.path.join(self.data_root, "captions")
        splits_file = os.path.join(self.data_root, "splits.txt")

        if not os.path.exists(splits_file):
            raise FileNotFoundError(f"Splits file not found: {splits_file}")

        valid_images = set()
        with open(splits_file, "r") as f:
            for line in f:
                img_name, split_tag = line.strip().split()
                if split_tag == self.split:
                    valid_images.add(img_name)

        self.samples = []
        for img_name in valid_images:
            img_path = os.path.join(images_dir, img_name)
            cap_path = os.path.join(
                captions_dir, img_name.replace(".jpg", ".txt")
            )

            if not os.path.exists(img_path) or not os.path.exists(cap_path):
                continue

            with open(cap_path, "r", encoding="utf-8") as f:
                captions = [c.strip() for c in f if c.strip()]

            for caption in captions:
                self.samples.append((img_path, caption))

    def __len__(self):
        if self.use_hf:
            return len(self.dataset)
        return len(self.samples)

    def __getitem__(self, idx):
        if self.use_hf:
            sample = self.dataset[idx]
            image = sample["image"]

            # ---- Caption normalization (CRITICAL) ----
            if "text" in sample:
                caption = sample["text"]

            elif "captions" in sample:
                caption = random.choice(sample["captions"])

            else:
                # Fallback: collect any caption_* fields
                captions = [v for k, v in sample.items() if k.startswith("caption")]
                if len(captions) == 0:
                    raise ValueError("No caption field found in CUB sample.")
                caption = random.choice(captions)

        else:
            image_path, caption = self.samples[idx]
            image = Image.open(image_path).convert("RGB")

        image = self.transform(image)
        return image, caption
