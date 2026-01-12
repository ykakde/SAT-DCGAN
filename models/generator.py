import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from models.attention import SelfAttention


class Generator(nn.Module):
    """
    SAT-DCGAN Generator

    - DCGAN-style transposed convolutions
    - Text-conditioned generation
    - Self-Attention for long-range dependency modeling
    - Spectral Normalization for training stability
    """

    def __init__(
        self,
        noise_dim: int = 100,
        text_dim: int = 512,
        base_channels: int = 64,
        image_channels: int = 3,
    ):
        """
        Args:
            noise_dim (int): Dimension of random noise vector z
            text_dim (int): Dimension of text embedding (T5 output)
            base_channels (int): Base number of feature channels
            image_channels (int): Output image channels (RGB = 3)
        """
        super().__init__()

        self.noise_dim = noise_dim
        self.text_dim = text_dim
        self.input_dim = noise_dim + text_dim

        # Project (z + text) into feature map
        self.fc = spectral_norm(
            nn.Linear(self.input_dim, base_channels * 8 * 4 * 4)
        )

        # Upsampling blocks (DCGAN-style)
        self.net = nn.Sequential(
            # 4x4 → 8x8
            spectral_norm(
                nn.ConvTranspose2d(
                    base_channels * 8,
                    base_channels * 4,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(True),

            # 8x8 → 16x16
            spectral_norm(
                nn.ConvTranspose2d(
                    base_channels * 4,
                    base_channels * 2,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(True),

            # Self-Attention at 16x16
            SelfAttention(base_channels * 2),

            # 16x16 → 32x32
            spectral_norm(
                nn.ConvTranspose2d(
                    base_channels * 2,
                    base_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(True),

            # 32x32 → 64x64
            spectral_norm(
                nn.ConvTranspose2d(
                    base_channels,
                    image_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.Tanh(),
        )

    def forward(self, noise, text_embedding):
        """
        Args:
            noise (Tensor): Random noise vector z [B, noise_dim]
            text_embedding (Tensor): Text embedding [B, text_dim]

        Returns:
            Tensor: Generated image [B, 3, 64, 64]
        """
        # Concatenate noise and text
        x = torch.cat([noise, text_embedding], dim=1)

        # Project and reshape
        x = self.fc(x)
        x = x.view(x.size(0), -1, 4, 4)

        # Generate image
        img = self.net(x)
        return img
