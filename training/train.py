import os
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models.generator import Generator
from models.discriminator import Discriminator
from models.text_encoder import T5TextEncoder
from training.losses import discriminator_loss, generator_loss


def train(
    dataloader: DataLoader,
    device: str = "cpu",
    noise_dim: int = 100,
    text_dim: int = 512,
    lr: float = 2e-4,
    beta1: float = 0.0,
    beta2: float = 0.9,
    ncritic: int = 5,
    epochs: int = 100,
    sample_dir: str = "samples",
    checkpoint_dir: str = "checkpoints",
):
    """
    Training loop for SAT-DCGAN (Wasserstein GAN).

    This implementation matches the training setup described
    in the paper (Algorithm 1).
    """

    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # --------------------
    # Loss tracking (NEW)
    # --------------------
    g_losses = []
    d_losses = []

    # --------------------
    # Models
    # --------------------
    G = Generator(
        noise_dim=noise_dim,
        text_dim=text_dim,
    ).to(device)

    D = Discriminator().to(device)

    text_encoder = T5TextEncoder(
        device=device,
        trainable=False,
    )

    # --------------------
    # Optimizers
    # --------------------
    optimizer_G = Adam(G.parameters(), lr=lr, betas=(beta1, beta2))
    optimizer_D = Adam(D.parameters(), lr=lr, betas=(beta1, beta2))

    # --------------------
    # Training loop
    # --------------------
    for epoch in range(epochs):
        for step, (real_images, captions) in enumerate(dataloader):

            real_images = real_images.to(device)

            # Encode text (frozen encoder)
            with torch.no_grad():
                text_embeddings = text_encoder(captions)

            batch_size = real_images.size(0)

            # --------------------
            # Train Discriminator
            # --------------------
            for _ in range(ncritic):
                z = torch.randn(batch_size, noise_dim, device=device)

                fake_images = G(z, text_embeddings).detach()

                real_scores = D(real_images)
                fake_scores = D(fake_images)

                d_loss = discriminator_loss(real_scores, fake_scores)

                optimizer_D.zero_grad()
                d_loss.backward()
                optimizer_D.step()

            # --------------------
            # Train Generator
            # --------------------
            z = torch.randn(batch_size, noise_dim, device=device)
            fake_images = G(z, text_embeddings)
            fake_scores = D(fake_images)

            g_loss = generator_loss(fake_scores)

            optimizer_G.zero_grad()
            g_loss.backward()
            optimizer_G.step()

            # --------------------
            # Record losses (NEW)
            # --------------------
            d_losses.append(d_loss.item())
            g_losses.append(g_loss.item())

            # --------------------
            # Logging
            # --------------------
            if step % 50 == 0:
                print(
                    f"[Epoch {epoch}/{epochs}] "
                    f"[Step {step}] "
                    f"[D loss: {d_loss.item():.4f}] "
                    f"[G loss: {g_loss.item():.4f}]"
                )

            # --------------------
            # Save generated samples
            # --------------------
            if step % 200 == 0:
                save_image(
                    fake_images[:16],
                    f"{sample_dir}/epoch{epoch}_step{step}.png",
                    normalize=True,
                )

        # --------------------
        # Save checkpoints (per epoch)
        # --------------------
        torch.save(
            G.state_dict(),
            f"{checkpoint_dir}/generator_epoch_{epoch}.pth",
        )
        torch.save(
            D.state_dict(),
            f"{checkpoint_dir}/discriminator_epoch_{epoch}.pth",
        )

    # --------------------
    # Save loss curves (NEW)
    # --------------------
    torch.save(
        {
            "g_losses": g_losses,
            "d_losses": d_losses,
        },
        f"{checkpoint_dir}/losses.pt",
    )
