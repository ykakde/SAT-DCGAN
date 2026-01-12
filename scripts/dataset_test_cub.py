from datasets import disable_caching
disable_caching()

from datasets import load_dataset
from data.cub.dataset import CUB200Dataset

# 1. Direct HF inspection (schema check)
print("=== Inspecting HF dataset schema ===")
hf_ds = load_dataset("cassiekang/cub200_dataset", split="train[:1%]")
print("HF keys:", hf_ds[0].keys())

# 2. Our dataset loader test
print("\n=== Testing CUB200Dataset loader ===")
ds = CUB200Dataset(
    split="train",
    use_hf=True
)

img, cap = ds[0]

print("Image shape:", img.shape)
print("Caption:", cap)
