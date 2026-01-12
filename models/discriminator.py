import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from models.attention import SelfAttention


class Discriminator(nn.Module):
    """
    SAT-DCGAN Discriminator (Wasserstein Critic)

    - DCGAN-style convolutional architecture
    - Spectral normalization for stability
    - Self-Attention for global structure modeling
    - Outputs a scalar score (no sigmoid)
    """

    def __init__(
        self,
        image_channels: int = 3,
        base_channels: int = 64,
    ):
        """
        Args:
            image_channels (int): Input image channels (RGB = 3)
            base_channels (int): Base number of feature channels
        """
        super().__init__()

        self.net = nn.Sequential(
            # 64x64 → 32x32
            spectral_norm(
                nn.Conv2d(
                    image_channels,
                    base_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 → 16x16
            spectral_norm(
                nn.Conv2d(
                    base_channels,
                    base_channels * 2,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # Self-Attention at 16x16
            SelfAttention(base_channels * 2),

            # 16x16 → 8x8
            spectral_norm(
                nn.Conv2d(
                    base_channels * 2,
                    base_channels * 4,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 8x8 → 4x4
            spectral_norm(
                nn.Conv2d(
                    base_channels * 4,
                    base_channels * 8,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                )
            ),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Final linear layer (critic score)
        self.fc = spectral_norm(
            nn.Linear(base_channels * 8 * 4 * 4, 1)
        )

    def forward(self, x):
        """
        Args:
            x (Tensor): Input image [B, 3, 64, 64]

        Returns:
            Tensor: Critic score [B, 1]
        """
        features = self.net(x)
        features = features.view(features.size(0), -1)
        score = self.fc(features)
        return score
