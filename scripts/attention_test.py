import torch
from models.attention import SelfAttention

x = torch.randn(2, 128, 16, 16)
attn = SelfAttention(128)

y = attn(x)

print("Input shape :", x.shape)
print("Output shape:", y.shape)
