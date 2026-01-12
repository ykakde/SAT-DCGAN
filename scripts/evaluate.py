import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from models.generator import Generator
from models.text_encoder import T5TextEncoder
from data.flickr8k.dataset import Flickr8kDataset
from data.cub.dataset import CUB200Dataset

from metrics.fid import calculate_fid
from metrics.inception_score import inception_score
from metrics.r_precision import r_precision
from metrics.clip_score import clip_score


def load_real_dataset(name, batch_size=32):
    if name.lower().startswith("flickr"):
        dataset = Flickr8kDataset(split="validation", use_hf=True)
    else:
        dataset = CUB200Dataset(split="test", use_hf=True)

    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def generate_images(
    generator,
    text_encoder,
    dataloader,
    device,
    noise_dim,
    out_dir,
    max_batches=50,
):
    os.makedirs(out_dir, exist_ok=True)
    generator.eval()

    img_id = 0
    with torch.no_grad():
        for b, (_, captions) in enumerate(dataloader):
            if b >= max_batches:
                break

            captions = captions
            text_emb = text_encoder(captions).to(device)
            z = torch.randn(text_emb.size(0), noise_dim, device=device)

            fake_images = generator(z, text_emb)

            for img in fake_images:
                torch.save(img.cpu(), f"{out_dir}/{img_id}.pt")
                img_id += 1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -----------------------
    # Configuration
    # -----------------------
    dataset_name = "Flickr8k"      # or "CUB-200-2011"
    noise_dim = 100
    batch_size = 32

    checkpoint_path = "checkpoints/generator_epoch_0.pth"
    gen_image_dir = "generated_images"

    # -----------------------
    # Load models
    # -----------------------
    G = Generator(noise_dim=noise_dim).to(device)
    G.load_state_dict(torch.load(checkpoint_path, map_location=device))
    G.eval()

    text_encoder = T5TextEncoder(device=device, trainable=False)

    # -----------------------
    # Load real dataset
    # -----------------------
    dataloader = load_real_dataset(dataset_name, batch_size)

    # -----------------------
    # Generate images
    # -----------------------
    print("Generating images...")
    generate_images(
        generator=G,
        text_encoder=text_encoder,
        dataloader=dataloader,
        device=device,
        noise_dim=noise_dim,
        out_dir=gen_image_dir,
    )

    # -----------------------
    # Evaluation Metrics
    # -----------------------
    print("Computing evaluation metrics...")

    fid = calculate_fid(
        real_dataloader=dataloader,
        fake_image_dir=gen_image_dir,
        device=device,
    )

    is_mean, is_std = inception_score(
        fake_image_dir=gen_image_dir,
        device=device,
    )

    rprec = r_precision(
        generator=G,
        text_encoder=text_encoder,
        dataloader=dataloader,
        device=device,
    )

    clip = clip_score(
        fake_image_dir=gen_image_dir,
        dataloader=dataloader,
        device=device,
    )

    print("========== RESULTS ==========")
    print(f"FID           : {fid:.4f}")
    print(f"InceptionScore: {is_mean:.4f} ± {is_std:.4f}")
    print(f"R-Precision   : {rprec:.4f}")
    print(f"CLIPScore     : {clip:.4f}")
    print("=============================")


if __name__ == "__main__":
    main()


