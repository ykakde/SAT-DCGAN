import os
import yaml
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from training.train import train
from data.flickr8k.dataset import Flickr8kDataset
from data.cub.dataset import CUB200Dataset


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config("configs/sat_dcgan.yaml")

    device = config["device"]
    dataset_name = config["dataset"]["name"]
    batch_size = config["dataset"]["batch_size"]
    num_workers = config["dataset"]["num_workers"]

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("samples", exist_ok=True)

    # -----------------------
    # Dataset (HF mode)
    # -----------------------
    if dataset_name.lower().startswith("flickr"):
        dataset = Flickr8kDataset(split="train", use_hf=True)
    else:
        dataset = CUB200Dataset(split="train", use_hf=True)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )

    # -----------------------
    # Train
    # -----------------------
    train(
        dataloader=dataloader,
        device=device,
        noise_dim=config["generator"]["noise_dim"],
        text_dim=config["generator"]["text_dim"],
        lr=config["training"]["optimizer"]["lr"],
        beta1=config["training"]["optimizer"]["beta1"],
        beta2=config["training"]["optimizer"]["beta2"],
        ncritic=config["training"]["ncritic"],
        epochs=config["training"]["epochs"],
    )


if __name__ == "__main__":
    main()
