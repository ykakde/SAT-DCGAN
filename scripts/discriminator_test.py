import torch
from models.discriminator import Discriminator

B = 4
x = torch.randn(B, 3, 64, 64)

D = Discriminator()
score = D(x)

print("Critic output shape:", score.shape)
