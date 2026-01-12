import torch
from models.generator import Generator

B = 4
z = torch.randn(B, 100)
text = torch.randn(B, 512)

G = Generator()
img = G(z, text)

print("Generated image shape:", img.shape)
