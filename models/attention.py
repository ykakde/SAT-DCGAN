import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """
    Self-Attention block as used in SAGAN.

    Enables modeling long-range dependencies in feature maps.
    Can be plugged into Generator or Discriminator.
    """

    def __init__(self, in_channels):
        """
        Args:
            in_channels (int): Number of input feature channels
        """
        super().__init__()

        self.in_channels = in_channels

        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv   = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        # Learnable scaling parameter
        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        """
        Args:
            x (Tensor): Feature map of shape [B, C, H, W]

        Returns:
            Tensor: Self-attended feature map of same shape
        """
        B, C, H, W = x.size()

        # Query: [B, C//8, H*W]
        proj_query = self.query_conv(x).view(B, -1, H * W).permute(0, 2, 1)

        # Key: [B, C//8, H*W]
        proj_key = self.key_conv(x).view(B, -1, H * W)

        # Attention map: [B, H*W, H*W]
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)

        # Value: [B, C, H*W]
        proj_value = self.value_conv(x).view(B, -1, H * W)

        # Weighted sum
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(B, C, H, W)

        # Residual connection
        out = self.gamma * out + x

        return out
